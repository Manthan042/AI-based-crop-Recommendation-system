import os
import numpy as np
import pickle
import json
import re
from flask import Flask, render_template, request, session, redirect
from paddleocr import PaddleOCR
from rapidfuzz import process, fuzz

# ---------- Flask Setup ----------
app = Flask(__name__)
app.secret_key = '56e08a446ed9264200b6b940148792c9'

# ---------- Create uploads directory if it doesn't exist ----------
uploads_dir = os.path.join("static", "uploads")
os.makedirs(uploads_dir, exist_ok=True)

# ---------- Load Model & Scalers ----------
model = pickle.load(open('model.pkl', 'rb'))
sc = pickle.load(open('standscaler.pkl', 'rb'))
ms = pickle.load(open('minmaxscaler.pkl', 'rb'))
