import os
import sys

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WURZEL)
sys.path.insert(0, os.path.join(WURZEL, "tools"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
