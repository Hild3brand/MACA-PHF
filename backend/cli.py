"""MACA-PHF command line interface.

Pemakaian:
    maca <perintah> [opsi]          (setelah `pip install -e .`)
    python -m backend.cli <perintah> [opsi]
    python maca.py <perintah> [opsi]

Jalankan `maca help` untuk daftar perintah.
"""
import argparse
import importlib
import json
import os
import platform
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = os.environ.get("MACA_CHECKPOINT", str(ROOT / "checkpoints" / "maca_m4.pt"))
SAMPLE_REQUEST = ROOT / "examples" / "sample_session.json"

# perintah yang meneruskan semua argumen ke skrip aslinya
PASSTHROUGH = {
    "train": ("backend.training.train_maca_phf", "Latih MACA-PHF multimodal (preset m3-*/m4-*)"),
    "baseline": ("backend.training.train_text_baselines", "Latih baseline teks a0/a1/a2 pada data sesi"),
    "basic": ("backend.training.train_basic", "Latih BoW-MLP / Transformer dasar (teks Bloom)"),
    "roberta": ("backend.training.train_roberta", "Latih XLM-RoBERTa (butuh unduh model ~1 GB)"),
    "ablation": ("backend.evaluation.ablation", "Uji statistik ablation dari CSV hasil"),
}

BEHAVIOR_KEYS = {"hints": 0, "revisions": 0, "time_on_task": 0.0, "clicks": 0,
                 "chart_type_changes": 0, "idle_ratio": 0.0}
CONTEXT_KEYS = {"topic": 0, "difficulty": 0, "task": 0}


# ----------------------------------------------------------------------------- utils
def _ok(msg):   print(f"  [OK]   {msg}")
def _warn(msg): print(f"  [!!]   {msg}")
def _err(msg):  print(f"  [GAGAL] {msg}")


def _run_passthrough(cmd, argv):
    module, _ = PASSTHROUGH[cmd]
    mod = importlib.import_module(module)
    sys.argv = [f"maca {cmd}"] + argv
    mod.main()


# ----------------------------------------------------------------------------- check
def cmd_check(args):
    print(f"MACA-PHF environment check  (root: {ROOT})\n")
    py = sys.version_info
    (_ok if py >= (3, 10) else _err)(f"Python {platform.python_version()} ({sys.executable})")
    from importlib.metadata import PackageNotFoundError, version
    failed = False
    for pkg, required in [("torch", True), ("numpy", True), ("scikit-learn", True), ("scipy", True),
                          ("pandas", True), ("fastapi", True), ("uvicorn", True),
                          ("pydantic", True), ("transformers", False), ("mlflow", False)]:
        try:
            _ok(f"{pkg} {version(pkg)}")
        except PackageNotFoundError:
            if required:
                _err(f"{pkg} belum terpasang  -> pip install -r requirements.txt")
                failed = True
            else:
                _warn(f"{pkg} belum terpasang (opsional)")
    try:
        import torch
        dev = "cuda (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "cpu"
        _ok(f"device: {dev}")
    except Exception:
        pass
    ck = Path(args.checkpoint)
    if ck.exists():
        _ok(f"checkpoint: {ck} ({ck.stat().st_size / 1024:.0f} KB)")
    else:
        _warn(f"checkpoint tidak ditemukan: {ck}  -> jalankan `maca quickstart`")
    print("\nSemua siap." if not failed else "\nAda dependensi wajib yang belum terpasang.")
    return 1 if failed else 0


# ----------------------------------------------------------------------------- data
def cmd_data(args):
    module = {"bloom": "backend.data.synthetic_bloom",
              "multimodal": "backend.data.synthetic_multimodal"}[args.kind]
    runpy.run_module(module, run_name="__main__")


# ----------------------------------------------------------------------------- predict
def _normalize(item, idx):
    if "text" not in item or "visualization" not in item:
        raise ValueError(f"interaksi #{idx}: wajib ada 'text' dan 'visualization'")
    behavior = {**BEHAVIOR_KEYS, **(item.get("behavior") or {})}
    since_prev = behavior.pop("seconds_since_previous", None)
    context = {**CONTEXT_KEYS, **(item.get("context") or {})}
    return dict(interaction_id=str(item.get("interaction_id", f"i{idx}")), text=item["text"],
                visualization=item["visualization"], behavior=behavior, context=context,
                seconds_since_previous=since_prev)


def cmd_predict(args):
    from backend.inference.service import LearnerStateService

    if args.text:
        spec = {"mark": args.mark, "encoding": {"x": {"field": "a"}, "y": {"field": "b"}}}
        if args.title:
            spec["title"] = args.title
        items = [{"text": args.text, "visualization": spec}]
        session_id = args.session
    else:
        path = Path(args.file or SAMPLE_REQUEST)
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            items, session_id = data, args.session
        else:
            items = data.get("interactions") or [data]
            session_id = data.get("session_id", args.session)
        print(f"# input: {path}")

    print(f"# checkpoint: {args.checkpoint}")
    svc = LearnerStateService(args.checkpoint)
    outputs = []
    for i, raw in enumerate(items):
        it = _normalize(raw, i)
        out = svc.update(session_id, it["interaction_id"], it["text"], it["visualization"],
                         it["behavior"], it["context"], it["seconds_since_previous"])
        outputs.append(out)
        if not args.json:
            cs, g = out["cognitive_state"], out["gating"]
            eng = "-" if cs["engagement"] is None else f"{cs['engagement']:.3f}"
            gates = " ".join(f"{k}={v:.2f}" for k, v in g.items())
            print(f"[step {out['meta']['step_index']}] bloom={out['meta']['bloom']:<10s} "
                  f"knowledge={cs['knowledge']:.3f} engagement={eng} | gating: {gates}")
            print(f"         text: {it['text'][:90]}")
    if args.json:
        print(json.dumps(outputs, indent=2, ensure_ascii=False))


# ----------------------------------------------------------------------------- serve
def cmd_serve(args):
    import uvicorn
    os.environ["MACA_CHECKPOINT"] = args.checkpoint
    print(f"API: http://{args.host}:{args.port}  (dokumentasi interaktif: /docs)")
    uvicorn.run("backend.api.main:app", host=args.host, port=args.port, reload=args.reload)


# ----------------------------------------------------------------------------- quickstart
def cmd_quickstart(args):
    out = args.save
    print("=" * 70)
    print("1/2  Melatih model MACA-PHF kecil (preset m4-3, data sintetis)")
    print("=" * 70)
    t0 = time.time()
    _run_passthrough("train", ["--preset", "m4-3", "--scenario", "cue", "--aux_affect", "1.0",
                               "--epochs", str(args.epochs), "--n_sessions", str(args.n_sessions),
                               "--seed", str(args.seed), "--csv", args.csv, "--save", out])
    print(f"\n(selesai dalam {time.time() - t0:.0f} detik)\n")
    print("=" * 70)
    print("2/2  Inferensi contoh sesi dengan checkpoint baru")
    print("=" * 70)
    cmd_predict(argparse.Namespace(text=None, file=None, session="demo", checkpoint=out,
                                   json=False, mark="bar", title=None))
    print(f"\nBerhasil! Jalankan API dengan:  maca serve --checkpoint {out}")


# ----------------------------------------------------------------------------- experiments
def cmd_experiment(args):
    presets = args.presets.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    total = len(presets) * len(seeds)
    n = 0
    for p in presets:
        for s in seeds:
            n += 1
            print(f"\n##### [{n}/{total}] preset={p} seed={s} scenario={args.scenario} #####")
            extra = ["--aux_affect", str(args.aux_affect)] if p.startswith("m4") and args.aux_affect > 0 else []
            _run_passthrough("train", ["--preset", p, "--seed", str(s), "--scenario", args.scenario,
                                       "--epochs", str(args.epochs), "--csv", args.csv] + extra)
    print(f"\nSelesai. Hasil ditambahkan ke {args.csv}. Analisis: "
          f"maca ablation --csv {args.csv} --scenario {args.scenario} --configs {args.presets} "
          f"--pairs <a:b,...>")


# ----------------------------------------------------------------------------- parser
def build_parser():
    p = argparse.ArgumentParser(
        prog="maca", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="MACA-PHF: Multimodal Adaptive Cognitive Attention - Learner state CLI",
        epilog="Perintah train/baseline/basic/roberta/ablation meneruskan semua opsi ke skrip aslinya;\n"
               "lihat `maca <perintah> --help` untuk opsi lengkapnya.")
    sub = p.add_subparsers(dest="cmd", metavar="<perintah>")

    s = sub.add_parser("check", help="Cek Python, dependensi, device, dan checkpoint")
    s.add_argument("--checkpoint", default=DEFAULT_CKPT)
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("data", help="Tampilkan contoh data sintetis")
    s.add_argument("kind", choices=["bloom", "multimodal"], nargs="?", default="multimodal")
    s.set_defaults(func=cmd_data)

    s = sub.add_parser("quickstart", help="Latih model kecil + demo inferensi (cek instalasi, ~1-3 menit CPU)")
    s.add_argument("--epochs", type=int, default=5)
    s.add_argument("--n_sessions", type=int, default=800)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--save", default="checkpoints/quickstart.pt")
    s.add_argument("--csv", default="results/quickstart.csv")
    s.set_defaults(func=cmd_quickstart)

    s = sub.add_parser("predict", help="Inferensi lokal tanpa server (dari file JSON atau --text)")
    s.add_argument("-f", "--file", help=f"JSON berisi satu interaksi / daftar / {{session_id, interactions}} "
                                        f"(default: {SAMPLE_REQUEST.relative_to(ROOT)})")
    s.add_argument("-t", "--text", help="Teks jawaban siswa (mode cepat, satu interaksi)")
    s.add_argument("--mark", default="bar", help="Jenis grafik untuk mode --text (bar/line/arc/point/rect/area)")
    s.add_argument("--title", default=None, help="Judul grafik untuk mode --text")
    s.add_argument("--session", default="cli-session")
    s.add_argument("--checkpoint", default=DEFAULT_CKPT)
    s.add_argument("--json", action="store_true", help="Cetak keluaran mentah JSON")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("serve", help="Jalankan REST API FastAPI (uvicorn)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--checkpoint", default=DEFAULT_CKPT)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("experiment", help="Jalankan banyak preset x seed sekaligus (hasil ke CSV)")
    s.add_argument("--presets", default="m3-3,m3-7,m4-3")
    s.add_argument("--seeds", default="1,2,3")
    s.add_argument("--scenario", choices=["base", "cue"], default="base")
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--aux_affect", type=float, default=0.0, help="diterapkan hanya ke preset m4-*")
    s.add_argument("--csv", default="results/experiment.csv")
    s.set_defaults(func=cmd_experiment)

    sub.add_parser("help", help="Tampilkan bantuan ini")
    for k, (_, h) in PASSTHROUGH.items():
        sub.add_parser(k, help=h, add_help=False)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if argv and argv[0] in PASSTHROUGH:
        return _run_passthrough(argv[0], argv[1:])
    parser = build_parser()
    if not argv or argv[0] == "help":
        parser.print_help()
        return 0
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
