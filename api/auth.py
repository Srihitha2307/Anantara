"""
Accounts, credits and payments for Anantara (MongoDB + Razorpay). Mounted by api/server.py.

  POST /api/register   {name, email, password}      -> sets a login cookie
  POST /api/login      {email, password}
  POST /api/logout
  GET  /api/me         {name, email, plan, credits}
  POST /api/checkout   {sku: "pro" | "pack50"}      -> Razorpay order for the browser checkout
  POST /api/verify     Razorpay handler payload     -> checks the signature, adds credits once

Environment (set on Render -> Environment; never commit them):
  MONGODB_URI          MongoDB Atlas connection string
  JWT_SECRET           long random string
  RAZORPAY_KEY_ID / RAZORPAY_KEY_SECRET   (rzp_test_ keys first)
  ANANTARA_AUTH=off    only for local tests: skips login and credit checks
"""
import base64
import hashlib
import hmac
import json
import os
import re
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel
from pymongo import MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError

router = APIRouter(prefix="/api")

FREE_SIGNUP_CREDITS = 10
FREE_MONTHLY_CREDITS = 5
PRODUCTS = {  # amount in paise (Rs 1 = 100). Change prices here AND in the pricing cards in web/index.html.
    "pro":    {"label": "Anantara Pro - 30 days", "amount": 149900, "credits": 150, "plan": "pro"},
    "pack50": {"label": "50 credit pack",         "amount": 29900,  "credits": 50},
}

_db = None


def db():
    global _db
    if _db is None:
        uri = os.getenv("MONGODB_URI")
        if not uri or not os.getenv("JWT_SECRET"):
            raise HTTPException(503, "Accounts are not configured yet (set MONGODB_URI and JWT_SECRET).")
        _db = MongoClient(uri, serverSelectionTimeoutMS=5000).get_default_database("anantara")
        _db.users.create_index("email", unique=True)
        _db.payments.create_index("order_id")
    return _db


def auth_off():
    return os.getenv("ANANTARA_AUTH", "").lower() == "off"


# ---- tiny in-memory rate limit for register/login (per IP) ----
_hits = {}


def _limit(request: Request, n=20, window=900):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    now = time.time()
    h = [t for t in _hits.get(ip, []) if now - t < window]
    if len(h) >= n:
        raise HTTPException(429, "Too many attempts. Please wait a few minutes.")
    h.append(now)
    _hits[ip] = h


def _month():
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _public(u):
    return {"name": u["name"], "email": u["email"], "plan": u.get("plan", "free"), "credits": u.get("credits", 0)}


def _set_cookie(request: Request, response: Response, uid):
    tok = jwt.encode({"id": str(uid), "exp": datetime.now(timezone.utc) + timedelta(days=7)},
                     os.environ["JWT_SECRET"], algorithm="HS256")
    secure = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
    response.set_cookie("anantara_t", tok, httponly=True, samesite="lax", secure=secure, max_age=7 * 86400)


def current_user(request: Request):
    """Return the signed-in user's document (after lazy monthly refresh) or raise 401."""
    from bson import ObjectId
    tok = request.cookies.get("anantara_t")
    try:
        uid = ObjectId(jwt.decode(tok, os.environ.get("JWT_SECRET", ""), algorithms=["HS256"])["id"])
    except Exception:
        raise HTTPException(401, "Please sign in.")
    d = db()
    u = d.users.find_one({"_id": uid})
    if not u:
        raise HTTPException(401, "Please sign in.")
    now = datetime.now(timezone.utc)
    if u.get("plan") == "pro" and u.get("pro_until") and u["pro_until"].replace(tzinfo=timezone.utc) < now:
        u = d.users.find_one_and_update({"_id": uid}, {"$set": {"plan": "free"}}, return_document=ReturnDocument.AFTER)
    if u.get("plan", "free") == "free" and u.get("month") != _month():
        u = d.users.find_one_and_update({"_id": uid, "month": u.get("month")},
                                        {"$inc": {"credits": FREE_MONTHLY_CREDITS}, "$set": {"month": _month()}},
                                        return_document=ReturnDocument.AFTER) or d.users.find_one({"_id": uid})
    return u


def charge(uid, cost):
    """Atomically take `cost` credits; returns the updated user, or None if the balance is too low."""
    return db().users.find_one_and_update({"_id": uid, "credits": {"$gte": cost}}, {"$inc": {"credits": -cost}},
                                          return_document=ReturnDocument.AFTER)


class Reg(BaseModel):
    name: str
    email: str
    password: str


class Login(BaseModel):
    email: str
    password: str


@router.post("/register")
def register(body: Reg, request: Request, response: Response):
    _limit(request)
    name, email = body.name.strip()[:80], body.email.strip().lower()
    if not name or not re.fullmatch(r"\S+@\S+\.\S+", email) or len(body.password) < 8:
        raise HTTPException(400, "Enter your name, a valid email and a password of at least 8 characters.")
    doc = {"name": name, "email": email, "plan": "free", "credits": FREE_SIGNUP_CREDITS, "month": _month(),
           "hash": bcrypt.hashpw(body.password.encode()[:72], bcrypt.gensalt(12)), "created": datetime.now(timezone.utc)}
    try:
        res = db().users.insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(409, "That email is already registered. Try signing in.")
    _set_cookie(request, response, res.inserted_id)
    return _public(doc)


@router.post("/login")
def login(body: Login, request: Request, response: Response):
    _limit(request)
    u = db().users.find_one({"email": body.email.strip().lower()})
    if not u or not bcrypt.checkpw(body.password.encode()[:72], u["hash"]):
        raise HTTPException(401, "Wrong email or password.")
    _set_cookie(request, response, u["_id"])
    return _public(u)


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie("anantara_t")
    return {"ok": True}


@router.get("/me")
def me(request: Request):
    if auth_off():
        return {"name": "Local test", "email": "local@test", "plan": "free", "credits": 999}
    return _public(current_user(request))


class Buy(BaseModel):
    sku: str


@router.post("/checkout")
def checkout(body: Buy, request: Request):
    u = current_user(request)
    p = PRODUCTS.get(body.sku)
    kid, ksec = os.getenv("RAZORPAY_KEY_ID"), os.getenv("RAZORPAY_KEY_SECRET")
    if not p:
        raise HTTPException(400, "Unknown product.")
    if not kid or not ksec:
        raise HTTPException(503, "Payments are not configured yet.")
    req = urllib.request.Request(
        "https://api.razorpay.com/v1/orders",
        data=json.dumps({"amount": p["amount"], "currency": "INR", "receipt": str(u["_id"])[:40]}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Basic " + base64.b64encode(f"{kid}:{ksec}".encode()).decode()})
    try:
        order = json.load(urllib.request.urlopen(req, timeout=15))
    except Exception:
        raise HTTPException(502, "Could not start the payment. Please try again.")
    db().payments.insert_one({"user": u["_id"], "order_id": order["id"], "sku": body.sku, "amount": p["amount"],
                              "status": "created", "created": datetime.now(timezone.utc)})
    return {"key": kid, "orderId": order["id"], "amount": p["amount"], "description": p["label"],
            "prefill": {"name": u["name"], "email": u["email"]}}


class Verify(BaseModel):
    razorpay_order_id: str
    razorpay_payment_id: str
    razorpay_signature: str


@router.post("/verify")
def verify(body: Verify, request: Request):
    u = current_user(request)
    expect = hmac.new(os.getenv("RAZORPAY_KEY_SECRET", "").encode(),
                      f"{body.razorpay_order_id}|{body.razorpay_payment_id}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expect, body.razorpay_signature):
        raise HTTPException(400, "Payment could not be verified.")
    pay = db().payments.find_one_and_update(  # status flip makes the credit grant happen exactly once
        {"order_id": body.razorpay_order_id, "user": u["_id"], "status": "created"},
        {"$set": {"status": "paid", "payment_id": body.razorpay_payment_id}})
    if not pay:
        raise HTTPException(409, "This payment was already processed.")
    p = PRODUCTS[pay["sku"]]
    upd = {"$inc": {"credits": p["credits"]}}
    if p.get("plan"):
        upd["$set"] = {"plan": p["plan"], "pro_until": datetime.now(timezone.utc) + timedelta(days=30)}
    return _public(db().users.find_one_and_update({"_id": u["_id"]}, upd, return_document=ReturnDocument.AFTER))


# ---------------- forgot password / delete account ----------------
def _mail(to, subject, html):
    """Send through Brevo's HTTPS API (Render's free tier blocks SMTP ports). Needs BREVO_API_KEY and MAIL_FROM."""
    key, frm = os.getenv("BREVO_API_KEY"), os.getenv("MAIL_FROM")
    if not key or not frm:
        raise HTTPException(503, "Password reset email is not configured yet.")
    req = urllib.request.Request(
        "https://api.brevo.com/v3/smtp/email",
        data=json.dumps({"sender": {"email": frm, "name": "Anantara"}, "to": [{"email": to}],
                         "subject": subject, "htmlContent": html}).encode(),
        headers={"api-key": key, "Content-Type": "application/json", "accept": "application/json"})
    urllib.request.urlopen(req, timeout=15)


class Forgot(BaseModel):
    email: str


class Reset(BaseModel):
    token: str
    password: str


class Delete(BaseModel):
    password: str


def _h(tok):
    return hashlib.sha256(tok.encode()).hexdigest()


@router.post("/forgot")
def forgot(body: Forgot, request: Request):
    _limit(request, n=8)
    if not os.getenv("BREVO_API_KEY") or not os.getenv("MAIL_FROM"):
        raise HTTPException(503, "Password reset email is not configured yet.")
    u = db().users.find_one({"email": body.email.strip().lower()})
    if u:  # same answer whether or not the email exists
        import secrets
        tok = secrets.token_urlsafe(32)
        db().resets.replace_one({"user": u["_id"]}, {"user": u["_id"], "h": _h(tok),
                                "exp": datetime.now(timezone.utc) + timedelta(minutes=30)}, upsert=True)
        link = (os.getenv("BASE_URL") or str(request.base_url)).rstrip("/") + "/?reset=" + tok
        try:
            _mail(u["email"], "Reset your Anantara password",
                  f'<p>Hi {u["name"]},</p><p><a href="{link}">Set a new password</a>. This link works for 30 minutes.</p>'
                  "<p>If you did not ask for this, ignore this email.</p>")
        except Exception:
            pass
    return {"ok": True}


@router.post("/reset")
def reset(body: Reset, request: Request):
    _limit(request)
    if len(body.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    r = db().resets.find_one_and_delete({"h": _h(body.token)})
    if not r or r["exp"].replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        raise HTTPException(400, "This reset link is invalid or has expired. Ask for a new one.")
    db().users.update_one({"_id": r["user"]}, {"$set": {"hash": bcrypt.hashpw(body.password.encode()[:72], bcrypt.gensalt(12))}})
    return {"ok": True}


@router.post("/delete")
def delete_account(body: Delete, request: Request, response: Response):
    u = current_user(request)
    if not bcrypt.checkpw(body.password.encode()[:72], u["hash"]):
        raise HTTPException(401, "Wrong password.")
    db().users.delete_one({"_id": u["_id"]})
    db().resets.delete_many({"user": u["_id"]})
    response.delete_cookie("anantara_t")  # payment records are kept for accounting
    return {"ok": True}
