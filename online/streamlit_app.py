"""Start file for the public dashboard, for example on Streamlit Community Cloud.

It shows made-up customers only, without an upload and without KKBox. The steps to put
it online are in docs/deployment.md. To try it on your own computer:

    python -m streamlit run online/streamlit_app.py --server.address 127.0.0.1
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:  # Streamlit only knows the folder of this file
    sys.path.insert(0, PROJECT_ROOT)
# Set here and not on the server, so that nobody can forget it
os.environ["CICPP_ONLINE"] = "1"

from dashboard.app import main  # noqa: E402  Needs the lines above

main()
