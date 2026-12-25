from dental_lesions.annotations import Box, ImageRecord
from dental_lesions.splits import load_split, save_split, stratified_split


def _records(n_pos=60, n_neg=40):
    recs = []
    for i in range(n_pos + n_neg):
        r = ImageRecord(image_id=i, file_name=f"{i}.png", width=1, height=1)
        if i < n_pos:
            r.boxes.append(Box(0, 0, 5, 5, "periapical"))
        recs.append(r)
    return recs


def test_partition_is_complete_and_disjoint():
    recs = _records()
    s = stratified_split(recs, seed=1)
    all_ids = s["train"] + s["val"] + s["test"]
    assert sorted(all_ids) == sorted(r.image_id for r in recs)
    assert len(set(all_ids)) == len(all_ids)


def test_deterministic_and_seed_sensitive():
    recs = _records()
    assert stratified_split(recs, seed=3) == stratified_split(recs, seed=3)
    assert stratified_split(recs, seed=3) != stratified_split(recs, seed=4)


def test_positive_rate_is_balanced():
    recs = _records()
    s = stratified_split(recs, seed=0)
    rate = {k: sum(1 for i in ids if recs[i].boxes) / len(ids) for k, ids in s.items()}
    for v in rate.values():
        assert abs(v - 0.6) < 0.1


def test_roundtrip(tmp_path):
    s = stratified_split(_records(), seed=0)
    save_split(s, tmp_path / "split.json", 0, (0.7, 0.15, 0.15))
    assert load_split(tmp_path / "split.json") == s
