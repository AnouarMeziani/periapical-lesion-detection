import json

import pytest

from dental_lesions.annotations import detect_scheme, load_records


def _write(tmp_path, data):
    p = tmp_path / "ann.json"
    p.write_text(json.dumps(data))
    return p


def _images(n):
    return [{"id": i, "file_name": f"img_{i}.png", "width": 100, "height": 50} for i in range(1, n + 1)]


def hierarchical():
    return {
        "images": _images(4),
        "categories_3": [{"id": 0, "name": "Caries"}, {"id": 1, "name": "Periapical lesion"}],
        "annotations": [
            {"image_id": 1, "category_id_3": 1, "bbox": [10, 10, 20, 20]},
            {"image_id": 1, "category_id_3": 0, "bbox": [0, 0, 5, 5]},          # other class: ignored
            {"image_id": 2, "category_id_3": 1, "segmentation": [[10, 10, 30, 10, 30, 40, 10, 40]]},
            {"image_id": 3, "category_id_3": 1, "bbox": [5, 5, 0, 10]},          # degenerate: dropped
            {"image_id": 3, "category_id": 7},                                   # no category_id_3: skipped
        ],
    }


def test_detect_scheme():
    assert detect_scheme(hierarchical()) == ("categories_3", "category_id_3")
    assert detect_scheme({"categories": []}) == ("categories", "category_id")
    with pytest.raises(ValueError):
        detect_scheme({"foo": 1})


def test_hierarchical_periapical(tmp_path):
    records, classes, dropped = load_records(_write(tmp_path, hierarchical()), keep=["periapical"])
    assert classes == ["periapical lesion"]
    assert dropped == 1
    by_id = {r.image_id: r for r in records}
    assert len(records) == 4                       # negatives are kept
    assert by_id[4].boxes == [] and by_id[3].boxes == []
    b = by_id[1].boxes[0]
    assert (b.x1, b.y1, b.x2, b.y2) == (10, 10, 30, 30)       # xywh -> xyxy
    s = by_id[2].boxes[0]
    assert (s.x1, s.y1, s.x2, s.y2) == (10, 10, 30, 40)       # from polygon


def test_all_classes_and_plain_coco(tmp_path):
    records, classes, _ = load_records(_write(tmp_path, hierarchical()), keep=None)
    assert classes == ["caries", "periapical lesion"]
    assert len(records[0].boxes) == 2

    plain = {"images": _images(1), "categories": [{"id": 1, "name": "periapical"}],
             "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]}]}
    records, classes, _ = load_records(_write(tmp_path, plain), keep=["periapical"])
    assert classes == ["periapical"] and len(records[0].boxes) == 1


def test_unknown_class_raises(tmp_path):
    with pytest.raises(ValueError):
        load_records(_write(tmp_path, hierarchical()), keep=["fracture"])
