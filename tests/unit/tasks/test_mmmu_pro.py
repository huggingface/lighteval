import re

from PIL import Image

from lighteval.tasks.tasks.mmmu_pro import mmmu_pro_prompt


def test_image_labels_match_attachment_positions():
    first_source_image = Image.new("RGB", (2, 1), "red")
    third_source_image = Image.new("RGB", (3, 1), "blue")
    doc = mmmu_pro_prompt(
        {
            "id": "reordered",
            "question": "Compare <image 3> with <image 1>. Look again at <image 3>.",
            "options": "['<image 1>', '<image 3>']",
            "answer": "B",
            "image_1": first_source_image,
            "image_3": third_source_image,
        }
    )

    assert [image.size for image in doc.images] == [(3, 1), (2, 1)]
    assert re.findall(r"\[image (\d+)\]", doc.query) == ["1", "2", "1", "2", "1"]
    assert doc.choices == ["A. [image 2]", "B. [image 1]"]
    assert doc.gold_index == 1
