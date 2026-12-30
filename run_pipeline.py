"""OA-WindowNet, from extracted public data and public checkpoints to cluster scores.

Default: inspect sources and print the plan without running model code.
Check external data and checkpoints on CPU: python run_pipeline.py --check-inputs
Explicit execution: python run_pipeline.py --execute   (Linux, BF16 CUDA).
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
D, WEIGHTS, RUN = map(Path, ("data", "weights", "oa_run"))
F, R, W, PX = (RUN / s for s in ("features", "results", "temp", "proxy_cache"))
M, V, O, FLAGS = F/"split_manifest.json", R/"validation", R/"proxy", R/"flags"
P = FLAGS/"restore-match.json"
MANIFEST = "bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf"
ETAG = "6D40078154FCC32B4DED6942F2FF3596-400"
POLICIES = ("full_50_frames", "official_compat")
SOURCE = {
    "src/stereo_seld": "__init__ config features splits paired_compare",
    "recoop": "activity calibrate calibrate_distance checkpoints describe_op evaluate fetch_audio get_pair make_semantic "
              "opaudio pipeline range_followup recfeatures recmetrics refine views wav_archive",
    "recoop/recmodels": "__init__ conformer model resnet",
    "acoustic": "acoustic_distance transfer",
    "shift": "shift_protocol shift_views",
    "second_semantic": "build_geometry fit_semantic predict_semantic rules score_semantic semantic_head",
    "energy_adapt": "energy_adapt transfer_energy",
    "spatial_physics": "learn_transfer physics range_teacher spatial_cv spatial_features",
    "trajectory": "motion router",
    "proxy": "augment decision learn_confidence make_proxy mix_features proxy_fit proxy_infer "
             "proxy_score proxy_truth sector_head sector_runs verify_proxy",
}
def require(test, reason):
    if not test:
        raise RuntimeError(reason)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def inspect_sources(root):
    require((root/"configs/experiments.yaml").is_file(), "Missing configs/experiments.yaml")
    for folder, names in SOURCE.items():
        for name in names.split():
            original = Path(folder)/(name+".py")
            compile((root/original).read_bytes(), str(original), "exec")
    for item in ("reproduce_tables.py", "rescore_predictions.py", "stats/tawl_only/tawl_stats.py"):
        compile((root/item).read_bytes(),item,"exec")


def check_manifest():
    validate_split(sha(M), read(M)["splits"])


def validate_split(digest, s):
    require(digest == MANIFEST, "Use the official v1.1.0 split and directory layout.")
    require([len(s[k]) for k in ("inner_train", "inner_val", "dev_test")] == [12758,3456,13786],
            "Unexpected split sizes")
    require(len(s["inner_val"] + s["inner_train"][::8]) == 5051, "Wrong calibration sample")


def cache_proof():
    import numpy as np
    check_manifest()
    hashes = {}
    for folder, marker, suffix in (("emb","complete",""), ("out","views-complete","_views")):
        require((R/folder/marker).read_text().strip() == MANIFEST, "Incomplete upstream cache")
        for stage, n in (("cal",5051), ("test",13786)):
            done = np.load(R/folder/(stage+"_done.npy"), allow_pickle=False)
            require(done.shape == (n,) and (done == 1).all(), "Missing cache rows")
            rel = f"{folder}/{stage}{suffix}.npy"
            a = np.load(R/rel, mmap_mode="r", allow_pickle=False)
            shape, dt = ((n,50,1536), np.float16) if folder == "emb" else ((n,2,50,13,5), np.float32)
            require(a.shape == shape and a.dtype == dt, f"Unexpected cache {rel}")
            hashes[rel] = sha(R/rel)
    for extra in ("out/view_identity.json","out/fitted.joblib","out/frozen.json","emb/precision.json"):
        hashes[extra]=sha(R/extra)
    FLAGS.mkdir()
    save(P, dict(origin="fresh_run", manifest=MANIFEST, calibration=5051, test=13786, bytes_verified=hashes))
    for src, name in (("acoustic_transfer/locked.json","acoustic-lock.json"),
                      ("acoustic_transfer/estimator.joblib","estimator.joblib"),
                      ("range_followup/locked.json","range-lock.json"),
                      ("context/shift_lock.json","shift_lock.json")):
        shutil.copyfile(R/src, FLAGS/name)
    (R/"reference").mkdir()
    for policy in POLICIES:
        for sub, name in (("out/audit","Author"), ("acoustic_transfer","AcousticMoment")):
            f = name+"_"+policy+".npz"
            shutil.copyfile(R/sub/f, R/"reference"/f)
            if name == "Author":
                shutil.copyfile(R/sub/f, R/f)


def prepare_proxy():
    require(read(R/"router/locked.json")["routes"] == {"isolated":"subset_energy","overlap":"teacher_80"},
            "Training-side routes differ from the report. No substitute is selected.")
    PX.mkdir()
    for label, folder in (("Routed","router"), ("Track","motion")):
        file = label+".npz"
        require(sha(W/file) == read(R/folder/"predicted.json")["files"][label], "Prediction changed")
        shutil.copyfile(W/file, PX/file)


def check_teachers():
    # Fail before inverting the trained convex combinations if a training gate differs.
    cfg = read(V/"locked.json")
    require(read(R/"energy/locked.json")["mix"] == .5 and cfg["range_weight"] == .75
            and cfg["angle_strength"] == 1/3, "Training-side weights differ from the report")
    require(read(V/"range_validation.json")["selected_name"] == "teacher_80",
            "Unexpected full-data teacher")


def compose():
    import numpy as np
    require(read(O/"locked.json")["parameters"]["Window"] == [0,1,0,.5], "Window rule mismatch")
    result = R/"tawl_only"
    result.mkdir()
    parents = {"Routed":read(R/"router/predicted.json")["files"]["Routed"],
               "Track":read(R/"motion/predicted.json")["files"]["Track"],
               "Window":read(O/"predicted.json")["variants"]["Window"]["sha256"]}
    for name, expected in parents.items():
        require(sha(PX/(name+".npz")) == expected, name+" changed")
    target = result/"TAWLOnly.npz"
    with np.load(PX/"Track.npz") as t, np.load(PX/"Window.npz") as w, np.load(PX/"Routed.npz") as r:
        for k in (t,w):
            np.testing.assert_array_equal(k["indices"], r["indices"])
        np.testing.assert_array_equal(t["azimuth"], r["azimuth"])
        np.testing.assert_array_equal(w["meters"], r["meters"])
        np.savez(target, indices=t["indices"], azimuth=w["azimuth"], meters=t["meters"])
    save(result/"predicted.json", dict(parents=parents, sha256=sha(target), manifest=MANIFEST))


def final_scores():
    import numpy as np
    from score_semantic import sparse, write, METRICS
    from recmetrics import load_truth, score_arrays
    from stereo_seld.paired_compare import scores
    check_manifest()
    target = R/"tawl_only"
    require(sha(target/"TAWLOnly.npz") == read(target/"predicted.json")["sha256"], "Changed composite")
    truth = load_truth(read(M)["splits"]["dev_test"], D)
    require(len(truth.keys) == 78 and len(truth.cells) == 935869, "Unexpected reference data")
    pred = sparse(target/"TAWLOnly.npz")
    rows, pairs = [], []
    weights = np.vstack([np.ones(78),np.random.default_rng(202503).multinomial(78,np.ones(78)/78,size=2000)])
    for policy in POLICIES:
        keys, st = score_arrays(truth,*pred,policy)
        np.savez_compressed(target/("TAWLOnly_"+policy+".npz"),keys=keys,stats=st)
        points = {}
        for label, folder in (("Author",R/"out/audit"),("Track",R/"motion"),
                              ("Routed",R/"router"),("TAWLOnly",target),("Window",O)):
            with np.load(folder/(label+"_"+policy+".npz"),allow_pickle=False) as z:
                np.testing.assert_array_equal(z["keys"],keys)
                pt = scores((weights @ z["stats"].reshape(78,-1)).reshape(-1,8,13))
                points[label] = pt
                rows.append(dict(variant=label,policy=policy,**{k:v[0] for k,v in pt.items()}))
        for b,a in (("Window","Author"), ("Window","Track"), ("Routed","Track"),
                    ("TAWLOnly","Track"), ("Window","Routed"), ("Window","TAWLOnly")):
            for k in METRICS:
                delta = points[b][k] - points[a][k]
                lo,hi = np.percentile(delta[1:],[2.5,97.5])
                pairs.append(dict(variant=b,vs=a,policy=policy,metric=k,diff=delta[0],
                                  lower=lo,upper=hi,draws=2000,seed=202503))
    write(R/"oa_summary.csv",rows)
    write(R/"oa_paired.csv",pairs)

def plan(sem):
    """Fixed argument vectors, with named in-process integrity and handoff steps."""
    steps = []
    def run(script, *args):
        cmd = ("-m",script) if script.startswith("stereo_seld.") else (script,)
        steps.append(tuple(map(str,(*cmd,*args))))
    def module(folder,name):
        return str(Path(folder)/(name+".py"))
    split = ("--manifest",M,"--data-root",D)
    run("stereo_seld.splits", *split, "--results-dir", R)
    steps.append(check_manifest)
    run("stereo_seld.features", *split, "--feat-dir", F, "--workers",4, "--cache-dtype","float32")
    for fit in (True,False):
        run("recoop/pipeline.py", *split, "--audio-root",D,"--weights",WEIGHTS,"--sem-weights",sem,
            "--cache",R/"emb","--folder",R/"out",*(("--only-fit",) if fit else ()))
        run("shift/shift_views.py", "--stage","cal" if fit else "test","--manifest",M,
            "--audio-root",D,"--semantic",R/"emb","--weights",WEIGHTS,"--base",R/"out","--out",R/"shift")
        run("shift/shift_protocol.py","--stage","fit" if fit else "test",*split,
            "--base",R/"out","--shifted",R/"shift","--folder",R/"context")
    for stage in ("fit","test"):
        run("recoop/range_followup.py","--stage",stage,*split,"--root",R,"--dest",R/"range_followup")
    run("acoustic/acoustic_distance.py","--feat-dir",F,"--views-dir",R/"out","--out",R/"acoustic")
    for stage in ("fit","test"):
        run("acoustic/transfer.py","--stage",stage,"--feat-dir",F,"--root",R,"--dest",R/"acoustic_transfer",
            *(("--data-root",D) if stage=="test" else ()))
    steps.append(cache_proof)
    head,energy,ref = R/"semantic",R/"energy",R/"reference"
    run("second_semantic/fit_semantic.py",*split,"--cache",R,"--cache-proof",P,"--dest",head,"--threads",3)
    run("second_semantic/build_geometry.py","--flags",FLAGS,"--cache",R,"--features",F,"--shift",R/"shift","--work",W)
    adapt = module("energy_adapt","transfer_energy")
    extra = ("--dest",energy,"--features",F)
    run(adapt,"--stage","fit",*extra)
    run("second_semantic/predict_semantic.py","--cache",R,"--work",W,"--model",head)
    extra += ("--head",head,"--work",W)
    run(adapt,"--stage","predict",*extra)
    run("second_semantic/score_semantic.py",*split,"--model",head,"--upstream",ref,"--work",W)
    run(adapt,"--stage","test",*extra,"--upstream",ref,"--data-root",D)
    for kind in ("direction","range"):
        run(module("spatial_physics","learn_transfer"),"--kind",kind,"--features",F,"--dest",V)
    physics = module("spatial_physics","physics")
    extra = ("--dest",V,"--parent",head,"--energy",energy)
    run(physics,"--stage","lock",*extra)
    steps.append(check_teachers)
    run(physics,"--stage","predict",*extra,"--features",F,"--cache",R,"--work",W)
    test = ("--features",F,"--work",W,"--data-root",D,"--upstream",ref)
    run(physics,"--stage","test",*extra,*test)
    extra = ("--dest",R/"motion","--physics",V)
    run("trajectory/motion.py","--stage","fit",*extra,"--features",F)
    run("trajectory/motion.py","--stage","predict",*extra,"--sem",head,"--cache",R,"--work",W)
    run("trajectory/motion.py","--stage","test",*extra,"--energy",energy,*test)
    run("trajectory/router.py","--stage","fit","--root",R)
    run("trajectory/router.py","--stage","predict","--root",R,"--work",W,"--cache",R)
    run("trajectory/router.py","--stage","test","--root",R,"--work",W,*split)
    steps.append(prepare_proxy)
    proxy_args = ("--work",PX,"--out",O)
    common = (*proxy_args,"--manifest",M,"--proof",P,"--cache",R)
    def views(stage,batch):
        run(module("proxy","make_proxy"),"--stage",stage,"--batch",batch,*common,"--weights",WEIGHTS,
            "--audio-root",D,"--encoder",sem)
    def sector(stage):
        run(module("proxy","sector_runs"),"--stage",stage,*common,"--features",F,"--epochs",20)
    views("mix",8)
    run(module("proxy","mix_features"),*proxy_args,"--manifest",M,"--audio-root",D)
    sector("fit")
    sector("mix")
    run(module("proxy","proxy_fit"),*proxy_args,*split)
    views("test",16)
    sector("test")
    run(module("proxy","proxy_infer"),*proxy_args,"--features",F,"--upstream",R,"--cache",R,"--proof",P)
    steps.append(compose)
    run(module("proxy","proxy_score"),*proxy_args,*split,"--upstream",R)
    run(module("proxy","verify_proxy"),R,"--manifest",M,"--out",RUN/"check_proxy")
    steps.append(final_scores)
    run("reproduce_tables.py","--record-dir",R,"--out",RUN/"report_tables")
    return steps


def check_encoder(sem):
    """Check the same keys used by the model, without moving them to CUDA."""
    import torch
    from opaudio import audio_state_dict, validate_audio_subset
    if sem.is_dir():
        marker = sem/"complete"
        require(marker.is_file() and marker.read_bytes().strip() == ETAG.encode(),
                f"{marker}: incomplete audio subset. Re-run fetch_audio.py from weights/.")
        return validate_audio_subset(sem)
    require(sem.stat().st_size == 15556854388, f"{sem}: unexpected ONE-PEACE file size")
    state = torch.load(sem, map_location="cpu", weights_only=True, mmap=True)
    return len(audio_state_dict(state))


def check_recordings(root, splits):
    import soundfile as sf
    from stereo_seld.config import AUDIO
    for rows in splits.values():
        for row in rows:
            path = root/row["wav"]
            info = sf.info(path)
            require((info.samplerate, info.frames, info.channels) == (AUDIO["sr"], AUDIO["n_samples"], 2),
                    f"{path}: expected 24 kHz, 120000 samples, stereo")


def check_inputs(sem):
    from stereo_seld.config import load_config
    from stereo_seld.splits import build_split_manifest
    from checkpoints import _FILES, _verify
    load_config()
    for name, size, digest in _FILES:
        _verify(WEIGHTS/name,size,digest)
    print("Verified ReCoOP pair. ONE-PEACE audio tensors:", check_encoder(sem), flush=True)
    for name,digest in (("stereo_dev.zip","801ce0507b57316f9dc2d886847d17c9"),
                        ("metadata_dev.zip","b8bbedd3bb680502f8e39e28f2f2e495")):
        archive = D/name
        if archive.exists():
            with archive.open("rb") as f:
                require(hashlib.file_digest(f,"md5").hexdigest() == digest, "Archive changed: "+name)
    print("Checking extracted fold layout, labels and WAV headers...", flush=True)
    manifest = build_split_manifest(D, None)
    validate_split(manifest["manifest_sha256"], manifest["splits"])
    check_recordings(D, manifest["splits"])
    print("Checked the official split and 30000 WAV headers.", flush=True)


def preflight(sem):
    require(sys.platform.startswith("linux"), "Use Linux for --execute")
    require(not RUN.exists() and not RUN.is_symlink(), "Save or move your existing oa_run directory first")
    import torch
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
    check_inputs(sem)
    RUN.mkdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Inspect and print only (default)")
    mode.add_argument("--check-inputs", action="store_true", help="Validate local data and weights on CPU, then exit")
    mode.add_argument("--execute", action="store_true", help="Start a fresh Linux CUDA run")
    parser.add_argument("--layout",type=Path,help="Source tree to inspect, dry run only")
    args = parser.parse_args()
    if (args.execute or args.check_inputs) and args.layout is not None:
        parser.error("--layout is for dry runs only")
    root = args.layout.resolve() if args.layout else ROOT
    inspect_sources(root)
    subset, full = WEIGHTS/"audio_tensors", WEIGHTS/"one-peace.pt"
    sem = full if not (root/subset).is_dir() and (root/full).is_file() else subset
    missing = [str(p) for p in (D/"stereo_dev",D/"metadata_dev") if not (root/p).is_dir()]
    missing += [str(p) for p in (WEIGHTS/"doa.pth", WEIGHTS/"sde.pth") if not (root/p).is_file()]
    if sem == subset and not (root/subset).is_dir():
        missing.append("weights/audio_tensors/ or weights/one-peace.pt")
    steps = plan(sem)
    print("EXECUTE" if args.execute else "CHECK INPUTS" if args.check_inputs else "DRY RUN",
          len(steps),"steps. Working directory: package root.", flush=True)
    if missing:
        print("External inputs absent:",", ".join(missing), flush=True)
    if args.execute or args.check_inputs:
        if missing:
            parser.error("Prepare the public data and weights first. See PIPELINE.md.")
        require(sys.version_info >= (3,11) and __debug__, "Use Python 3.11+ without -O")
        os.chdir(ROOT)
        sys.dont_write_bytecode = True
        paths = [str(ROOT/"src")] + [str(ROOT/d) for d in SOURCE if "/" not in d]
        sys.path[:0] = paths
        os.environ.pop("PYTHONOPTIMIZE",None)
        os.environ.update(PYTHONPATH=os.pathsep.join(paths),PYTHONDONTWRITEBYTECODE="1",
                          OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1")
        if args.check_inputs:
            check_inputs(sem)
            print("Inputs OK. No training or inference was run.")
            return
        preflight(sem)
    for i,step in enumerate(steps,1):
        desc = "["+step.__name__+"]" if callable(step) else shlex.join(("python","-B","-u",*step))
        print(f"{i:02d} {desc}",flush=True)
        if args.execute:
            if callable(step):
                step()
            else:
                subprocess.run([sys.executable,"-B","-u",*step],cwd=ROOT,check=True)
    print("Done: oa_run/results/oa_summary.csv" if args.execute else
          "Source syntax and layout checked. No training, inference, downloads or output writes.")


if __name__ == "__main__":
    main()
