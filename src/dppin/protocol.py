"""Immutable cycle-held-out evaluation contract for 36 DPPIN timepoints.

Labels at t+1 determine the split; the boundary transitions 11->12 and
23->24 belong respectively to validation and testing. The test regime is
rolling one-step-ahead evaluation: once a test graph is observed, it may be
used to forecast the following test graph. This is not a 12-step batch forecast.
"""
PROTOCOL_ID = "cycle1_train_cycle2_validation_cycle3_test_v1"
CYCLE = 12
TRAIN_END = 11                 # train-only feature normalisation: observations 0..11
FIRST_SOURCE = 2              # backward Pearson requires observations t-2,t-1,t
TRAIN_SOURCES = tuple(range(2, 11))       # 2->3 ... 10->11
VAL_SOURCES = tuple(range(11, 23))        # 11->12 ... 22->23
TEST_SOURCES = tuple(range(23, 35))       # 23->24 ... 34->35


def verify_contract():
    assert set(t+1 for t in TRAIN_SOURCES) <= set(range(12))
    assert tuple(t+1 for t in VAL_SOURCES) == tuple(range(12,24))
    assert tuple(t+1 for t in TEST_SOURCES) == tuple(range(24,36))
    assert TRAIN_END == 11 and FIRST_SOURCE == 2

verify_contract()
