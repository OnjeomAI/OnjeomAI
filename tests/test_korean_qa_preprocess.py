"""data/korean_qa/preprocess.py — 선택지 순서·지문 단위 분할 검사 (GPU 불필요)"""
import importlib.util, json, os, random

_spec = importlib.util.spec_from_file_location(
    "preprocess", os.path.join(os.path.dirname(__file__), "..", "data", "korean_qa", "preprocess.py"))
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


def _write(tmp_path, name, passage, wrong, answer):
    data = {"learning_data_info": [
        {"class_name": k, "class_info_list": [{"text_description": v}]}
        for k, v in {"지문": passage, "문항": "알맞은 것은?", "오답": wrong, "정답": answer, "해설": "해설"}.items()
    ]}
    (tmp_path / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_answer_is_not_always_last():
    choices = pp.order_choices("① 가\n② 나\n④ 라\n⑤ 마", "③ 다")
    assert choices.split("\n") == ["① 가", "② 나", "③ 다", "④ 라", "⑤ 마"]


def test_answer_without_space_after_symbol():
    choices = pp.order_choices("② 나\n③ 다\n④ 라\n⑤ 마", "①가")
    assert choices.split("\n")[0] == "①가"


def test_same_passage_stays_in_one_split(tmp_path):
    for p in range(20):
        for q in range(3):
            _write(tmp_path, f"{p}_{q}.json", f"지문{p}", "① a\n② b\n④ d\n⑤ e", "③ c")
    out = tmp_path / "out"
    pp.main(str(tmp_path), str(out), train_ratio=0.8, seed=1)
    load = lambda f: [json.loads(l)["input"].split("[문항]")[0] for l in open(out / f, encoding="utf-8")]
    train, val = set(load("train.jsonl")), set(load("val.jsonl"))
    assert train and val and not (train & val)
    # 정답이 마지막 줄인 문항이 없어야 함
    for l in open(out / "val.jsonl", encoding="utf-8"):
        assert not json.loads(l)["input"].rstrip().endswith("③ c")
