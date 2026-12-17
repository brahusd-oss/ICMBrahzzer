import os
import tempfile

# never touch the real library of saved solves during tests
os.environ.setdefault("ICMBRAHZZER_LIBRARY", tempfile.mkdtemp(prefix="icmb-lib-"))
os.environ.setdefault("ICMBRAHZZER_LEAKS", tempfile.mkdtemp(prefix="icmb-leaks-"))
