"""Frozen split. Test seeds generated after previous development experiments."""
from geometry640_sensors import WORK

BASE=WORK/'prior'
TRAIN=tuple(f'tr-{i}-{k}' for i in range(10200,10210) for k in ('city','town'))
TEST=tuple(f'novel-{i}-{k}' for i,k in [(290271,'city'),(290272,'town'),(290273,'city')])
FRAMES=(16,34,54,71)
YAWS=(0,-45,45)
assert {n.split('-')[1] for n in TRAIN}.isdisjoint(n.split('-')[1] for n in TEST)


def anchors(n):
    return [round((i+.5)*n/10) for i in range(10)]
