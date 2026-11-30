"""How well a recorded video shows the signer: the share of frames where pose and hands were found.

It is computed from the stored features, so it works for webcam recordings and imported videos alike.
Feature layout (see mediapipe_utils.extractk): pose (132), right hand (63), [face], left hand (63).
"""

import numpy as np

POSE_SIZE = 33 * 4
HAND_SIZE = 21 * 3


def sequence_quality(frames):
    """Return {'pose_rate', 'hand_rate', 'frames'} for one video of shape (frames, features)."""
    frames = np.asarray(frames)
    pose = frames[:, :POSE_SIZE]
    right = frames[:, POSE_SIZE : POSE_SIZE + HAND_SIZE]
    left = frames[:, -HAND_SIZE:]
    pose_seen = np.any(pose != 0, axis=1)
    hand_seen = np.any(right != 0, axis=1) | np.any(left != 0, axis=1)
    return {
        "pose_rate": float(pose_seen.mean()) if len(frames) else 0.0,
        "hand_rate": float(hand_seen.mean()) if len(frames) else 0.0,
        "frames": int(len(frames)),
    }


def describe(quality, min_hand_rate):
    """One line for the log or the page, with a warning when hands were rarely visible."""
    text = f"hands visible in {quality['hand_rate']:.0%} of frames, pose in {quality['pose_rate']:.0%}"
    if quality["hand_rate"] < min_hand_rate:
        text += (
            f" (below {min_hand_rate:.0%}: check lighting and keep your hands in view; "
            "re-record this video if the sign was not clear)"
        )
    return text
