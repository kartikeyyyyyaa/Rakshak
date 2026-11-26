"""Label classes.

The DEPLOYED model has one class: 0 = person (anyone to be rescued, real or
dummy, in any pose). Our own annotations carry more detail so we can measure
recall per pose and mask out regions nobody can label honestly:

    source label id   meaning                       becomes in training
    0                 person, lying / prone         0 person
    1                 person, sitting / kneeling    0 person
    2                 person, standing / walking    0 person
    3                 ignore region                 masked out (grey fill)
    4                 mannequin / dummy, any pose   0 person

Public datasets map to "person, pose unknown" (-1).
"""

PERSON = 0

LYING, SITTING, STANDING, IGNORE, DUMMY = 0, 1, 2, 3, 4
POSE_UNKNOWN = -1

POSE_NAMES = {
    LYING: "lying",
    SITTING: "sitting",
    STANDING: "standing",
    DUMMY: "dummy",
    POSE_UNKNOWN: "unknown",
}

# own-annotation class id -> pose tag kept for evaluation
OWN_LABEL_TO_POSE = {0: LYING, 1: SITTING, 2: STANDING, 4: DUMMY}
