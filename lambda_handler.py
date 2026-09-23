import os
import sys

root_dir = os.path.dirname(os.path.abspath(__file__))
vendor_dir = os.path.join(root_dir, "vendor")
src_dir = os.path.join(root_dir, "src")

for p in [vendor_dir, src_dir, root_dir]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

from a2wsgi import WSGIMiddleware
from mangum import Mangum
from api import create_app

app = create_app()
handler = Mangum(WSGIMiddleware(app))
