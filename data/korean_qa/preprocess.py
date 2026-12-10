"""
AI Hub 국어 교과 지문형 문제 JSON → JSONL 변환 스크립트

사용법:
    python data/korean_qa/preprocess.py
    python data/korean_qa/preprocess.py --data_dir data/Training/라벨링데이터 --output_dir output/korean_qa_v2
"""
import os, json, random, glob, argparse, hashlib

CHOICE_SYMBOLS = ["①", "②", "③", "④", "⑤"]


def order_choices(wrong: str, answer: str) -> str:
    """오답 줄과 정답 줄을 선택지 번호(①~⑤) 순서로 합친다.

    원본 JSON은 오답(예: ①②④⑤)과 정답(예: ③)이 따로 있어서, 단순히 이어 붙이면
    정답이 언제나 마지막 줄에 온다. 그러면 모델이 내용 대신 '마지막 선택지'를 외우고,
    검증 정답률도 그 위치 단서 때문에 부풀려진다
    (v2 검증 세트에서 '마지막 줄 고르기' 규칙만으로 96.6%).
    """
    lines = [l.strip() for l in (wrong + "\n" + answer).split("\n") if l.strip()]

    def key(line):
        for i, sym in enumerate(CHOICE_SYMBOLS):
            if line.startswith(sym):
                return i
        return len(CHOICE_SYMBOLS)  # 번호 없는 줄은 뒤로 (원래 순서 유지)

    return "\n".join(sorted(lines, key=key))


def passage_key(sample) -> str:
    """같은 지문의 문항이 train/val에 나뉘어 들어가지 않도록 지문 기준으로 묶는다."""
    passage = sample["input"].split("[문항]")[0]
    return hashlib.md5(passage.encode("utf-8")).hexdigest()


def parse_sample(json_path):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    fields = {}
    for item in data.get("learning_data_info", []):
        name  = item["class_name"]
        texts = [ci["text_description"] for ci in item.get("class_info_list", [])]
        fields[name] = "\n".join(texts).strip()

    passage  = fields.get("지문", "")
    question = fields.get("문항", "")
    wrong    = fields.get("오답", "")
    answer   = fields.get("정답", "")
    explain  = fields.get("해설", "")

    if not passage or not question or not answer:
        return None

    choices = order_choices(wrong, answer) if wrong else answer
    inp = f"[지문]\n{passage}\n\n[문항]\n{question}\n{choices}"
    out = f"정답: {answer}"
    if explain:
        out += f"\n\n해설: {explain}"

    return {"input": inp, "output": out}


def save_jsonl(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def main(data_dir, output_dir, train_ratio=0.9, seed=42):
    random.seed(seed)

    json_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.json"), recursive=True))
    print(f"JSON 파일 {len(json_files)}개 발견")

    if not json_files:
        raise FileNotFoundError(f"JSON 파일 없음: {data_dir}")

    samples, errors = [], 0
    for path in json_files:
        s = parse_sample(path)
        if s:
            samples.append(s)
        else:
            errors += 1

    print(f"파싱 완료 — 유효: {len(samples)}개 / 오류: {errors}개")

    # 지문 단위로 섞어서 나눈다 (같은 지문의 다른 문항이 val에 있으면 검증이 쉬워짐)
    groups = {}
    for s in samples:
        groups.setdefault(passage_key(s), []).append(s)
    keys = sorted(groups)
    random.shuffle(keys)
    cut = int(len(keys) * train_ratio)
    train = [s for k in keys[:cut] for s in groups[k]]
    val   = [s for k in keys[cut:] for s in groups[k]]
    samples = train + val
    split = len(train)

    train_path = os.path.join(output_dir, "train.jsonl")
    val_path   = os.path.join(output_dir, "val.jsonl")

    save_jsonl(samples[:split], train_path)
    save_jsonl(samples[split:], val_path)

    print(f"저장 완료 — Train: {split}건 ({train_path})")
    print(f"저장 완료 — Val:   {len(samples) - split}건 ({val_path})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data/Training/라벨링데이터")
    parser.add_argument("--output_dir", default="output/korean_qa_v2")
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.data_dir, args.output_dir, args.train_ratio, args.seed)
