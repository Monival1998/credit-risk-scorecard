"""Download the public data set into data/."""
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent / "data"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

DATA.mkdir(exist_ok=True)
with urlopen(URL) as response:
    zipfile.ZipFile(io.BytesIO(response.read())).extractall(DATA)
