import os
import tempfile

# never touch the real library of saved solves during tests
os.environ.setdefault("ICMBRAHZZER_LIBRARY", tempfile.mkdtemp(prefix="icmb-lib-"))
