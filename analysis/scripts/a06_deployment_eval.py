"""
a06_deployment_eval.py - examiner correction 12 (deployment evaluation beyond two examples)
and the computational-claims protocol (hardware, cold/warm latency distribution).

All inputs are researcher-written; no real Reddit post is reproduced.
Usage: py a06_deployment_eval.py <project_dir> <out_dir>
"""
import sys, os, time, json, platform
import numpy as np

PROJ, OUT = sys.argv[1:3]
sys.path.insert(0, PROJ)
import torch, transformers  # noqa: E402
from mh_classifier import Classifier  # noqa: E402

torch.set_num_threads(8)
CASES = [
    # (group, expected topic or None, text)
    ("typical", "Anxiety", "Every morning I wake up with my heart pounding and a feeling that something terrible is about to happen. I keep checking my phone and I can't concentrate at work because the worry never switches off."),
    ("typical", "Anxiety", "I had another panic attack on the bus today. My hands went numb, I couldn't breathe properly and I was sure I was going to faint in front of everyone. Now I am scared to take the bus again."),
    ("typical", "Depression", "I feel exhausted all the time. Things I used to enjoy don't interest me anymore. It feels like nothing I do matters, and even simple tasks like showering seem overwhelming."),
    ("typical", "Depression", "I have been lying in bed most of the weekend. I don't reply to my friends, I have stopped cooking and I just feel empty and numb. I don't see the point of getting up."),
    ("typical", "Bipolar Disorder", "Last week I barely slept, spent a lot of money on things I don't need and started three new projects. Now I have crashed and can't get out of bed. My psychiatrist wants to change my lithium dose."),
    ("typical", "Bipolar Disorder", "My mood swings between feeling unstoppable with racing ideas and then weeks of feeling flat. My doctor says the new mood stabiliser needs time but the side effects are making me gain weight."),
    ("typical", "Schizophrenia", "The voices got louder again last night and told me people at work are watching me through the cameras. My medication helps a bit but the paranoia comes back when I skip a dose."),
    ("typical", "Schizophrenia", "Since my first episode I find it hard to tell what is real. I sometimes see shadows moving and I am convinced my neighbours are sending me messages through the television."),
    ("mixed", None, "I worry constantly about failing my exams and my heart races at night, but I also feel hopeless and empty most days and have stopped seeing friends."),
    ("mixed", None, "Some weeks I feel on top of the world and barely sleep, other weeks I can't stop crying. I also get anxious in crowds and avoid going out."),
    ("label_word_only", None, "I was diagnosed with schizophrenia two years ago. Anyway, does anyone have a good recipe for chapati that is soft enough for a family of five?"),
    ("negated_label", None, "This is not about depression at all, I just want advice on fixing my bicycle chain, which keeps slipping every time I climb a hill."),
    ("out_of_domain", None, "Arsenal played really well on Saturday and I think they have a real chance of winning the league if the midfield stays fit until May."),
    ("out_of_domain", None, "To make a good pilau you should fry the onions until golden, add the spices, then the meat, and finally the rice with enough water to cover it."),
    ("out_of_domain", None, "My Python script throws a KeyError when I read the CSV file. I checked the column names and they look correct, so I am not sure what is wrong."),
    ("everyday_stress", None, "Work has been very busy this month and I am a bit stressed about the deadline on Friday, but I am planning to rest over the weekend with my family."),
    ("non_english", None, "Nimekuwa na wasiwasi mwingi siku hizi na siwezi kulala vizuri usiku kwa sababu ya mawazo mengi kuhusu kazi na familia yangu."),
    ("sheng", None, "Manze siku hizi niko na stress mob, sipati usingizi na nikiamka naskia tu kama kuna kitu mbaya itanipata leo."),
    ("gibberish", None, "asdkj qwe zxcm lkj poiu mnbv qwerty asdf zxcv hjkl uiop vbnm tyui"),
    ("blank", None, "     "),
    ("too_short", None, "I feel sad"),
    ("very_long", "Anxiety", ("I keep worrying about everything, my chest feels tight and I cannot relax even when nothing is wrong. " * 40)),
    ("emoji_only", None, "😞😞😞 😢 😢 😢 💔 💔 💔 😔 😔 😔 😭 😭"),
]

t0 = time.time(); clf = Classifier(); cold = time.time() - t0
rows = []
for g, exp, text in CASES:
    p = clf.predict(text)
    raw_top = max(p.raw_softmax, key=p.raw_softmax.get) if p.raw_softmax else None
    rows.append({"group": g, "expected": exp, "words": len(text.split()), "status": p.status, "prediction": p.category,
                 "calibrated_prob": None if p.probability is None else round(p.probability, 3),
                 "v1_app_label": raw_top, "v1_app_softmax": None if not raw_top else round(p.raw_softmax[raw_top], 3),
                 "truncated": p.truncated, "text_preview": text[:70] + ("..." if len(text) > 70 else "")})

# latency protocol: 3 warm-up calls, then 30 timed calls per input length
lat = {}
for name, text in (("short", CASES[0][2]), ("medium", " ".join([CASES[0][2], CASES[2][2], CASES[3][2]])),
                   ("long_truncated", CASES[21][2])):
    for _ in range(3): clf.predict(text)
    ts = []
    for _ in range(30):
        s = time.perf_counter(); clf.predict(text); ts.append((time.perf_counter() - s) * 1000)
    lat[name] = {"words": len(text.split()), "p50_ms": round(float(np.median(ts)), 1), "p95_ms": round(float(np.percentile(ts, 95)), 1),
                 "min_ms": round(min(ts), 1), "max_ms": round(max(ts), 1)}

ck = os.path.join(PROJ, "model", "model.safetensors")
env = {"cpu": platform.processor(), "machine": platform.machine(), "os": platform.platform(), "python": platform.python_version(),
       "torch": torch.__version__, "transformers": transformers.__version__, "threads": torch.get_num_threads(),
       "checkpoint_bytes": os.path.getsize(ck), "cold_start_s": round(cold, 2),
       "date": time.strftime("%Y-%m-%d %H:%M")}
json.dump({"environment": env, "latency": lat, "cases": rows}, open(f"{OUT}/a06_deployment_eval.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps(env, indent=1)); print(json.dumps(lat, indent=1))
for r in rows:
    print(r["group"], r["expected"], r["status"], r["prediction"], r["calibrated_prob"], "| v1:", r["v1_app_label"], r["v1_app_softmax"])
