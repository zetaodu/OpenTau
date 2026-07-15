from __future__ import annotations

import pandas as pd

from claude.ph2d.build_ph2d_subtask_response_dataset import (
    build_subtask_labels,
    extract_pick_object_and_target,
    extract_pour_terms,
)


def test_extract_pick_object_and_target_from_human_prompt():
    task = "pick a colorful toy cube with the right hand and place it in the plastic bin"

    assert extract_pick_object_and_target(task) == ("colorful toy cube", "plastic bin")


def test_extract_pick_object_and_target_from_robot_prompt():
    task = "grasp a bottle of coke zero and place it in the plastic bin"

    assert extract_pick_object_and_target(task) == ("bottle of coke zero", "plastic bin")


def test_extract_pick_object_and_target_supports_plastic_box():
    task = "grasp a red coca cola can with the right hand and place it in a plastic box"

    assert extract_pick_object_and_target(task) == ("red coca cola can", "plastic box")


def test_extract_pour_terms_from_multi_clause_prompt():
    task = (
        "grasp a black chocolate bottle on the yellow plate with the right hand, "
        "grasp a red party cup with the left hand, pour the black chocolate into the cup, "
        "place the cup back, place the bottle on the purple plate"
    )

    assert extract_pour_terms(task) == {
        "bottle": "black chocolate bottle",
        "cup": "red party cup",
        "liquid": "black chocolate",
        "start": "yellow plate",
        "end": "purple plate",
    }


def test_build_pick_labels_use_prompt_specific_object():
    df = pd.DataFrame(
        {
            "frame_index": [0, 1, 2, 3, 4, 5],
        }
    )

    labels = build_subtask_labels(
        df,
        coarse_task="pick_cube",
        task_text="pick a pink cube with the right hand and place it in the plastic bin",
    )

    assert labels == [
        "approach the pink cube",
        "grasp the pink cube",
        "lift the pink cube",
        "move the pink cube to the plastic bin",
        "place the pink cube in the plastic bin",
        "release the pink cube",
    ]


def test_build_pour_labels_use_prompt_specific_terms():
    df = pd.DataFrame({"frame_index": [0, 1, 2, 3, 4, 5]})

    labels = build_subtask_labels(
        df,
        coarse_task="pour_chocolate",
        task_text=(
            "grasp a black chocolate bottle on the yellow plate with the right hand, "
            "grasp a gray plastic cup with the left hand, pour the black chocolate into the cup, "
            "place the cup back, place the bottle on the purple plate"
        ),
    )

    assert labels == [
        "approach the black chocolate bottle and gray plastic cup",
        "grasp the black chocolate bottle and gray plastic cup",
        "lift the black chocolate bottle",
        "move the black chocolate bottle above the gray plastic cup",
        "pour the black chocolate into the gray plastic cup",
        "place the gray plastic cup and black chocolate bottle down",
    ]
