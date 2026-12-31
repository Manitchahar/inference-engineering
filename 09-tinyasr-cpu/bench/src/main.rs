use std::collections::VecDeque;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use tinyasr::{Models, Transcription};

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
}

fn pin_current_thread(core: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        let mut mask = [0u64; 16];
        let word = core / 64;
        if word >= mask.len() {
            return false;
        }
        mask[word] = 1u64 << (core % 64);
        let rc = unsafe { sched_setaffinity(0, core::mem::size_of_val(&mask), mask.as_ptr()) };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = core;
        false
    }
}

fn read_vm_kb(key: &str) -> u64 {
    let Ok(s) = fs::read_to_string("/proc/self/status") else { return 0; };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(v) = tok.parse::<u64>() {
                    return v;
                }
            }
        }
    }
    0
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[derive(Clone)]
struct Utt {
    id: usize,
    path: String,
    audio_s: f64,
    ref_text: String,
    pcm: Vec<f32>,
}

fn load_manifest(path: &str, max_utts: Option<usize>, shard: Option<(usize, usize)>, lpt_shard: bool) -> Vec<Utt> {
    let text = fs::read_to_string(path).expect("read manifest");
    let mut all = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut parts = line.splitn(4, '\t');
        let id: usize = parts.next().unwrap().parse().unwrap();
        let p = parts.next().unwrap().to_string();
        let audio_s: f64 = parts.next().unwrap().parse().unwrap();
        let ref_text = parts.next().unwrap_or("").to_string();
        all.push(Utt { id, path: p, audio_s, ref_text, pcm: Vec::new() });
    }
    if let Some(m) = max_utts {
        all.truncate(m);
    }
    let selected = if let Some((rank, world)) = shard {
        if lpt_shard {
            let mut order: Vec<usize> = (0..all.len()).collect();
            order.sort_by(|&a, &b| all[b].audio_s.partial_cmp(&all[a].audio_s).unwrap());
            let mut bins = vec![0.0f64; world];
            let mut mine = Vec::new();
            for idx in order {
                let best = (0..world)
                    .min_by(|&a, &b| bins[a].partial_cmp(&bins[b]).unwrap())
                    .unwrap();
                bins[best] += all[idx].audio_s;
                if best == rank {
                    mine.push(all[idx].clone());
                }
            }
            mine.sort_by(|a, b| b.audio_s.partial_cmp(&a.audio_s).unwrap());
            mine
        } else {
            all.into_iter().enumerate().filter(|(i, _)| i % world == rank).map(|(_, u)| u).collect()
        }
    } else {
        all
    };
    let mut loaded = Vec::with_capacity(selected.len());
    for mut u in selected {
        let bytes = fs::read(&u.path).expect("read f32 pcm");
        assert!(bytes.len() % 4 == 0, "pcm byte length not multiple of 4");
        let mut pcm = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            pcm.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        u.pcm = pcm;
        loaded.push(u);
    }
    loaded
}

fn join_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

fn transcribe_one(models: &Models, pcm: &[f32], lang: &str, beam: usize, direct: bool) -> String {
    if direct {
        #[cfg(feature = "direct-api")]
        {
            return models.transcribe_direct(pcm, lang, beam).expect("transcribe_direct");
        }
        #[cfg(not(feature = "direct-api"))]
        {
            panic!("direct-api feature not compiled");
        }
    }
    let mut tr = Transcription::new(models, lang, beam).expect("Transcription::new");
    tr.push(pcm);
    tr.finish();
    let mut all_words = Vec::new();
    for chunk in tr {
        all_words.extend(chunk);
    }
    join_words(&all_words)
}

/// Low-overhead spinning barrier pool for `Models::set_parallel_for`.
struct SpinJob {
    f: *const (dyn Fn(usize) + Sync + 'static),
    n: usize,
}

unsafe impl Sync for SpinJob {}

struct SpinShared {
    epoch: AtomicU64,
    next: AtomicUsize,
    remaining: AtomicUsize,
    job: AtomicPtr<SpinJob>,
    quit: AtomicBool,
    busy: AtomicBool,
}

struct SpinPool {
    sh: Arc<SpinShared>,
    threads: usize,
}

impl SpinPool {
    fn new(threads: usize, cores: Vec<usize>) -> Self {
        let sh = Arc::new(SpinShared {
            epoch: AtomicU64::new(0),
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            job: AtomicPtr::new(core::ptr::null_mut()),
            quit: AtomicBool::new(false),
            busy: AtomicBool::new(false),
        });
        for w in 1..threads {
            let sh_w = Arc::clone(&sh);
            let core_opt = cores.get(w).copied();
            thread::Builder::new()
                .name(format!("spin-{w}"))
                .spawn(move || {
                    if let Some(c) = core_opt {
                        pin_current_thread(c);
                    }
                    let mut seen = 0u64;
                    loop {
                        let mut spins = 0u32;
                        loop {
                            let cur = sh_w.epoch.load(Ordering::Acquire);
                            if cur != seen {
                                seen = cur;
                                break;
                            }
                            if sh_w.quit.load(Ordering::Relaxed) {
                                return;
                            }
                            core::hint::spin_loop();
                            spins += 1;
                            if spins > 200_000 {
                                thread::yield_now();
                                spins = 0;
                            }
                        }
                        if sh_w.quit.load(Ordering::Relaxed) {
                            return;
                        }
                        let job_ptr = sh_w.job.load(Ordering::Acquire);
                        if !job_ptr.is_null() {
                            let job = unsafe { &*job_ptr };
                            let f = unsafe { &*job.f };
                            let n = job.n;
                            loop {
                                let i = sh_w.next.fetch_add(1, Ordering::Relaxed);
                                if i >= n {
                                    break;
                                }
                                f(i);
                            }
                        }
                        sh_w.remaining.fetch_sub(1, Ordering::Release);
                    }
                })
                .expect("spawn spin worker");
        }
        Self { sh, threads }
    }

    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n <= 1 || self.threads <= 1 {
            (0..n).for_each(f);
            return;
        }
        if self
            .sh
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            (0..n).for_each(f);
            return;
        }
        // SAFETY: only the lifetime is erased. `job` lives on this stack frame and
        // we spin until `remaining == 0` (Acquire) before clearing `self.sh.job` and returning.
        let f_static: &'static (dyn Fn(usize) + Sync) = unsafe { core::mem::transmute(f) };
        let job = SpinJob { f: f_static as *const _, n };
        self.sh.job.store(&job as *const SpinJob as *mut SpinJob, Ordering::Release);
        self.sh.next.store(0, Ordering::Relaxed);
        self.sh.remaining.store(self.threads - 1, Ordering::Release);
        self.sh.epoch.fetch_add(1, Ordering::Release);

        loop {
            let i = self.sh.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
        while self.sh.remaining.load(Ordering::Acquire) > 0 {
            core::hint::spin_loop();
        }
        self.sh.job.store(core::ptr::null_mut(), Ordering::Release);
        self.sh.busy.store(false, Ordering::Release);
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.sh.quit.store(true, Ordering::Release);
    }
}

#[derive(Clone)]
struct UttRes {
    id: usize,
    audio_s: f64,
    wall_s: f64,
    worker: usize,
    ref_text: String,
    hyp: String,
}

fn load_models(tzf: &str, vad: &str, threads: usize, custom_par: bool, pin_cores: &[usize]) -> Models {
    let mut m = Models::load_file(Path::new(tzf), Path::new(vad)).expect("Models::load_file");
    if custom_par && threads > 1 {
        let pool = SpinPool::new(threads, pin_cores.to_vec());
        m.set_parallel_for(threads, move |n, f| pool.run(n, f));
    } else {
        m.set_threads(threads);
    }
    m
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = parse_arg(&args, "--mode").unwrap_or_else(|| "sequential".into());
    let tzf = parse_arg(&args, "--tzf").expect("--tzf required");
    let vad = parse_arg(&args, "--vad").expect("--vad required");
    let manifest = parse_arg(&args, "--manifest").expect("--manifest required");
    let out_path = parse_arg(&args, "--out").expect("--out required");
    let lang = parse_arg(&args, "--lang").unwrap_or_else(|| "en".into());
    let beam: usize = parse_arg(&args, "--beam").and_then(|s| s.parse().ok()).unwrap_or(4);
    let threads: usize = parse_arg(&args, "--threads").and_then(|s| s.parse().ok()).unwrap_or(1);
    let workers: usize = parse_arg(&args, "--workers").and_then(|s| s.parse().ok()).unwrap_or(1);
    let max_utts: Option<usize> = parse_arg(&args, "--max-utts").and_then(|s| s.parse().ok());
    let warmup_n: usize = parse_arg(&args, "--warmup").and_then(|s| s.parse().ok()).unwrap_or(1);
    let lpt = has_flag(&args, "--lpt");
    let pin = has_flag(&args, "--pin");
    let direct = has_flag(&args, "--direct");
    let barrier_stdin = has_flag(&args, "--barrier-stdin");
    let pin_offset: usize = parse_arg(&args, "--pin-offset").and_then(|s| s.parse().ok()).unwrap_or(0);
    let cpu_list: Vec<usize> = parse_arg(&args, "--cpus")
        .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_default();
    let shard: Option<(usize, usize)> = parse_arg(&args, "--shard").map(|s| {
        let mut it = s.split('/');
        let r: usize = it.next().unwrap().parse().unwrap();
        let w: usize = it.next().unwrap().parse().unwrap();
        (r, w)
    });
    let lpt_shard = has_flag(&args, "--lpt-shard");
    let custom_par = mode == "custom_par";

    let map_core = |idx: usize| -> usize {
        if !cpu_list.is_empty() {
            cpu_list[idx % cpu_list.len()]
        } else {
            idx
        }
    };

    if pin && (mode == "sequential" || mode == "custom_par" || shard.is_some()) {
        pin_current_thread(map_core(pin_offset));
    }

    let utts = load_manifest(&manifest, max_utts, shard, lpt_shard);
    let total_audio_s: f64 = utts.iter().map(|u| u.audio_s).sum();

    let cores: Vec<usize> = if pin {
        (0..threads).map(|i| map_core(pin_offset + i)).collect()
    } else {
        Vec::new()
    };

    let t_load = Instant::now();
    let models_opt = if mode == "multi_separate" {
        None
    } else {
        Some(Arc::new(load_models(&tzf, &vad, threads, custom_par, &cores)))
    };
    let load_s = t_load.elapsed().as_secs_f64();

    // Warmup before barrier
    if warmup_n > 0 && !utts.is_empty() {
        let warm_m = match &models_opt {
            Some(m) => Arc::clone(m),
            None => Arc::new(load_models(&tzf, &vad, threads, false, &[])),
        };
        for u in utts.iter().take(warmup_n) {
            let _ = transcribe_one(&warm_m, &u.pcm, &lang, beam, direct);
        }
    }

    if barrier_stdin {
        println!("READY");
        let _ = io::stdout().flush();
        let stdin = io::stdin();
        let mut line = String::new();
        let _ = stdin.lock().read_line(&mut line);
    }

    let rss_before_kb = read_vm_kb("VmRSS:");
    let t_wall0 = Instant::now();
    let mut results: Vec<UttRes> = Vec::with_capacity(utts.len());

    if mode == "sequential" || mode == "custom_par" {
        let m = models_opt.as_ref().unwrap();
        for u in &utts {
            let t0 = Instant::now();
            let hyp = transcribe_one(m, &u.pcm, &lang, beam, direct);
            let wall_s = t0.elapsed().as_secs_f64();
            results.push(UttRes {
                id: u.id,
                audio_s: u.audio_s,
                wall_s,
                worker: 0,
                ref_text: u.ref_text.clone(),
                hyp,
            });
        }
    } else if mode == "multi_shared" || mode == "multi_separate" {
        let mut order: Vec<usize> = (0..utts.len()).collect();
        if lpt {
            order.sort_by(|&a, &b| utts[b].audio_s.partial_cmp(&utts[a].audio_s).unwrap());
        }
        let shared_m = models_opt.clone();
        // Preload separate models before timing window so model load time doesn't pollute inference timing
        let sep_models: Vec<Arc<Models>> = if mode == "multi_separate" {
            (0..workers)
                .map(|_| Arc::new(load_models(&tzf, &vad, threads, false, &[])))
                .collect()
        } else {
            Vec::new()
        };
        let queue = Arc::new(Mutex::new(VecDeque::from(order)));
        let utts_arc = Arc::new(utts);
        let res_arc = Arc::new(Mutex::new(Vec::with_capacity(utts_arc.len())));

        let mut handles = Vec::with_capacity(workers);
        // Re-anchor wall time after separate model loads
        let t_par0 = Instant::now();
        for w in 0..workers {
            let q = Arc::clone(&queue);
            let u_ref = Arc::clone(&utts_arc);
            let r_ref = Arc::clone(&res_arc);
            let m_w = match &shared_m {
                Some(m) => Arc::clone(m),
                None => Arc::clone(&sep_models[w]),
            };
            let lang_w = lang.clone();
            let cpu_list_w = cpu_list.clone();
            handles.push(thread::spawn(move || {
                if pin {
                    let c = if !cpu_list_w.is_empty() {
                        cpu_list_w[(pin_offset + w * threads) % cpu_list_w.len()]
                    } else {
                        pin_offset + w * threads
                    };
                    pin_current_thread(c);
                }
                loop {
                    let next_idx = {
                        let mut guard = q.lock().unwrap();
                        guard.pop_front()
                    };
                    let Some(idx) = next_idx else { break; };
                    let u = &u_ref[idx];
                    let t0 = Instant::now();
                    let hyp = transcribe_one(&m_w, &u.pcm, &lang_w, beam, direct);
                    let wall_s = t0.elapsed().as_secs_f64();
                    r_ref.lock().unwrap().push(UttRes {
                        id: u.id,
                        audio_s: u.audio_s,
                        wall_s,
                        worker: w,
                        ref_text: u.ref_text.clone(),
                        hyp,
                    });
                }
            }));
        }
        for h in handles {
            h.join().expect("worker join");
        }
        let wall_par = t_par0.elapsed().as_secs_f64();
        results = Arc::try_unwrap(res_arc).ok().unwrap().into_inner().unwrap();
        results.sort_by_key(|r| r.id);
        let rss_after_kb = read_vm_kb("VmRSS:");
        let hwm_kb = read_vm_kb("VmHWM:");
        write_json(&out_path, &mode, threads, workers, beam, lpt, pin, direct, load_s, wall_par, total_audio_s, rss_before_kb, rss_after_kb, hwm_kb, &results);
        return;
    } else {
        panic!("unknown mode: {mode}");
    }

    let wall_s = t_wall0.elapsed().as_secs_f64();
    let rss_after_kb = read_vm_kb("VmRSS:");
    let hwm_kb = read_vm_kb("VmHWM:");
    results.sort_by_key(|r| r.id);
    write_json(&out_path, &mode, threads, workers, beam, lpt, pin, direct, load_s, wall_s, total_audio_s, rss_before_kb, rss_after_kb, hwm_kb, &results);
}

#[allow(clippy::too_many_arguments)]
fn write_json(
    out_path: &str,
    mode: &str,
    threads: usize,
    workers: usize,
    beam: usize,
    lpt: bool,
    pin: bool,
    direct: bool,
    load_s: f64,
    wall_s: f64,
    total_audio_s: f64,
    rss_before_kb: u64,
    rss_after_kb: u64,
    hwm_kb: u64,
    results: &[UttRes],
) {
    let xrt = if wall_s > 0.0 { total_audio_s / wall_s } else { 0.0 };
    let rtf = if total_audio_s > 0.0 { wall_s / total_audio_s } else { 0.0 };
    let mut s = String::with_capacity(results.len() * 256 + 512);
    s.push_str("{\n");
    s.push_str(&format!("  \"mode\": \"{}\",\n", json_escape(mode)));
    s.push_str(&format!("  \"threads\": {},\n", threads));
    s.push_str(&format!("  \"workers\": {},\n", workers));
    s.push_str(&format!("  \"beam\": {},\n", beam));
    s.push_str(&format!("  \"lpt\": {},\n", lpt));
    s.push_str(&format!("  \"pin\": {},\n", pin));
    s.push_str(&format!("  \"direct\": {},\n", direct));
    s.push_str(&format!("  \"n_utts\": {},\n", results.len()));
    s.push_str(&format!("  \"load_s\": {:.6},\n", load_s));
    s.push_str(&format!("  \"wall_s\": {:.6},\n", wall_s));
    s.push_str(&format!("  \"audio_s\": {:.6},\n", total_audio_s));
    s.push_str(&format!("  \"xrt\": {:.4},\n", xrt));
    s.push_str(&format!("  \"rtf\": {:.6},\n", rtf));
    s.push_str(&format!("  \"rss_before_mb\": {:.2},\n", rss_before_kb as f64 / 1024.0));
    s.push_str(&format!("  \"rss_after_mb\": {:.2},\n", rss_after_kb as f64 / 1024.0));
    s.push_str(&format!("  \"peak_rss_mb\": {:.2},\n", hwm_kb as f64 / 1024.0));
    s.push_str("  \"utterances\": [\n");
    for (i, r) in results.iter().enumerate() {
        let comma = if i + 1 < results.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"id\": {}, \"audio_s\": {:.6}, \"wall_s\": {:.6}, \"worker\": {}, \"ref\": \"{}\", \"hyp\": \"{}\"}}{}\n",
            r.id,
            r.audio_s,
            r.wall_s,
            r.worker,
            json_escape(&r.ref_text),
            json_escape(&r.hyp),
            comma
        ));
    }
    s.push_str("  ]\n}\n");
    fs::write(out_path, s).expect("write json");
}
