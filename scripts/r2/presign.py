"""URL firmada (SigV4, en la query) para leer o escribir un objeto de R2 sin pasar las claves.

uso: python3 presign.py GET|PUT CLAVE_DEL_OBJETO [SEGUNDOS]
Lee R2_ACCOUNT_ID, R2_BUCKET, R2_ACCESS_KEY_ID y R2_SECRET_ACCESS_KEY del entorno.
La CLI de AWS solo firma GET; el PUT hace falta para que la instancia suba el aftrk.
Solo biblioteca estándar.
"""
import datetime
import hashlib
import hmac
import os
import sys
from urllib.parse import quote


def presign(method, key, expires, account, bucket, access, secret, now=None):
    host = f"{account}.r2.cloudflarestorage.com"
    now = now or datetime.datetime.now(datetime.timezone.utc)
    amz_date, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    scope = f"{day}/auto/s3/aws4_request"
    path = "/" + quote(f"{bucket}/{key}", safe="/-_.~")
    params = {
        "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
        "X-Amz-Credential": f"{access}/{scope}",
        "X-Amz-Date": amz_date,
        "X-Amz-Expires": str(expires),
        "X-Amz-SignedHeaders": "host",
    }
    query = "&".join(f"{quote(k, safe='-_.~')}={quote(v, safe='-_.~')}" for k, v in sorted(params.items()))
    canonical = f"{method}\n{path}\n{query}\nhost:{host}\n\nhost\nUNSIGNED-PAYLOAD"
    to_sign = f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}"
    k = f"AWS4{secret}".encode()
    for part in (day, "auto", "s3", "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    return f"https://{host}{path}?{query}&X-Amz-Signature={sig}"


def _selfcheck():
    # Ejemplo de la documentación de AWS (GET presignado de examplebucket/test.txt), con host
    # y región cambiados a los de R2 no hay vector público; se comprueba la forma y que es estable.
    t = datetime.datetime(2013, 5, 24, tzinfo=datetime.timezone.utc)
    a = presign("GET", "a b/c.mp4", 60, "acct", "bkt", "AK", "SK", t)
    assert a == presign("GET", "a b/c.mp4", 60, "acct", "bkt", "AK", "SK", t)
    assert a.startswith("https://acct.r2.cloudflarestorage.com/bkt/a%20b/c.mp4?X-Amz-Algorithm=AWS4-HMAC-SHA256")
    assert presign("PUT", "x", 60, "acct", "bkt", "AK", "SK", t) != presign("GET", "x", 60, "acct", "bkt", "AK", "SK", t)


if __name__ == "__main__":
    if sys.argv[1:] == ["--prueba"]:
        _selfcheck()
        print("ok")
        sys.exit(0)
    method, key = sys.argv[1].upper(), sys.argv[2]
    expires = int(sys.argv[3]) if len(sys.argv) > 3 else 7200
    e = os.environ
    print(presign(method, key, expires, e["R2_ACCOUNT_ID"], e["R2_BUCKET"], e["R2_ACCESS_KEY_ID"], e["R2_SECRET_ACCESS_KEY"]))
