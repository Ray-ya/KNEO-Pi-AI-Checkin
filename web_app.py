import csv
import datetime
import io
import json
import subprocess
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import db

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI來點名 · 智慧人像互動點名系統</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 128 128'%3E%3Crect x='6' y='6' width='116' height='116' rx='28' fill='%23FAF6EE' stroke='%23243E5C' stroke-width='6'/%3E%3Ccircle cx='64' cy='64' r='28' fill='%23EBF1F6' stroke='%23547A5E' stroke-width='4'/%3E%3Ccircle cx='64' cy='54' r='11' fill='%23243E5C'/%3E%3Crect x='75' y='75' width='35' height='35' rx='9.5' fill='%23C84B31' stroke='%23FAF6EE' stroke-width='3'/%3E%3Ctext x='92.5' y='99' text-anchor='middle' font-family='sans-serif' font-weight='900' font-size='19' fill='%23FFF'%3EAI%3C/text%3E%3C/svg%3E" />
<style>
  :root {
    --washi: #F7F4EE;
    --washi-deep: #EFE9DD;
    --paper: #FFFDF9;
    --ink: #222926;
    --ink-soft: #5E6863;
    --line: #E0D8C8;
    --line-strong: #C9BEA9;
    --indigo: #243E5C;
    --indigo-soft: #EBF1F6;
    --matcha: #547A5E;
    --matcha-soft: #EBF3ED;
    --shu: #C84B31;
    --shu-soft: #FBECE8;
    --kitsune: #B8862D;
    --kitsune-soft: #FBF4E4;
    --shadow-sm: 0 2px 10px rgba(34, 41, 38, 0.045);
    --shadow-md: 0 10px 28px rgba(34, 41, 38, 0.065);
    --radius: 14px;
    --font-sans: "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", "Hiragino Sans", sans-serif;
    --font-serif: "Noto Serif TC", "PMingLiU", "Hiragino Mincho ProN", Georgia, serif;
  }

  * { box-sizing: border-box; }

  body {
    margin: 0;
    color: var(--ink);
    font-family: var(--font-sans);
    background-color: var(--washi);
    background-image:
      radial-gradient(circle at 12% 8%, rgba(84, 122, 94, 0.06) 0%, transparent 40%),
      radial-gradient(circle at 88% 12%, rgba(36, 62, 92, 0.05) 0%, transparent 38%),
      radial-gradient(rgba(36, 62, 92, 0.035) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 24px 24px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }

  /* ── Top Noren-inspired Header ── */
  .top-bar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(255, 253, 249, 0.90);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--line);
    box-shadow: 0 2px 12px rgba(34, 41, 38, 0.03);
  }
  .top-bar::before {
    content: "";
    display: block;
    height: 3px;
    background: linear-gradient(90deg, var(--indigo) 0%, var(--matcha) 55%, var(--shu) 100%);
  }
  .top-inner {
    max-width: 1360px;
    margin: 0 auto;
    padding: 13px 24px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }
  .brand-wrap {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  /* Custom AI來點名 Icon Crest */
  .brand-icon {
    width: 48px;
    height: 48px;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 5px rgba(36, 62, 92, 0.14));
  }
  .brand-title {
    margin: 0;
    font-family: var(--font-serif);
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.03em;
    color: var(--indigo);
  }
  .hw-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    color: var(--ink);
    opacity: 0.78;
    margin-top: 2px;
  }
  .status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--matcha);
    box-shadow: 0 0 0 3px rgba(84, 122, 94, 0.18);
    display: inline-block;
  }
  .header-actions {
    display: flex;
    align-items: center;
    gap: 9px;
    flex-wrap: wrap;
  }
  .clock-pill {
    font-family: var(--font-sans);
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 6px 14px;
    border-radius: 999px;
    background: var(--washi-deep);
    border: 1px solid var(--line-strong);
    color: var(--indigo);
  }

  /* ── Layout Grid ── */
  .container {
    max-width: 1360px;
    margin: 0 auto;
    padding: 22px 24px 40px;
    display: grid;
    grid-template-columns: 1.32fr 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 1020px) {
    .container { grid-template-columns: 1fr; padding: 16px; }
  }

  /* ── Washi Cards ── */
  .card {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 20px;
    box-shadow: var(--shadow-sm);
    transition: box-shadow 0.2s ease, border-color 0.2s ease;
  }
  .card:hover {
    box-shadow: var(--shadow-md);
    border-color: var(--line-strong);
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin: 0 0 14px 0;
    padding-bottom: 10px;
    border-bottom: 1px dashed var(--line);
  }
  .card-head h2 {
    margin: 0;
    font-family: var(--font-serif);
    font-size: 17px;
    font-weight: 700;
    color: var(--indigo);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .kamon-tag {
    font-family: var(--font-sans);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    padding: 2px 9px;
    border-radius: 999px;
    background: var(--washi-deep);
    color: var(--ink-soft);
    border: 1px solid var(--line);
  }

  /* ── Stream Frame (Shoji Window matching Washi Kiosk) ── */
  .stream-frame {
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--line-strong);
    background: var(--washi);
    box-shadow: var(--shadow-sm);
    cursor: pointer;
    transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
  }
  .stream-frame:hover {
    border-color: var(--indigo);
    box-shadow: 0 8px 24px rgba(36, 62, 92, 0.14);
  }
  .stream-frame img {
    width: 100%;
    display: block;
    aspect-ratio: 16 / 9;
    object-fit: contain;
    background: var(--washi);
  }
  .stream-zoom-hint {
    position: absolute;
    right: 12px;
    bottom: 12px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    background: rgba(36, 62, 92, 0.88);
    color: #FFFDF9;
    border: 1px solid rgba(255, 253, 249, 0.35);
    backdrop-filter: blur(6px);
    box-shadow: 0 4px 12px rgba(24, 34, 46, 0.22);
    pointer-events: none;
  }
  .stream-frame:hover .stream-zoom-hint {
    background: var(--shu);
  }

  /* ── Camera Zoom & Check-in Modal ── */
  .zoom-modal {
    position: fixed;
    inset: 0;
    z-index: 120;
    background: rgba(18, 25, 34, 0.84);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 18px;
  }
  .zoom-modal.open { display: flex; }
  .zoom-shell {
    width: min(94vw, 1120px);
    max-height: 92vh;
    background: #1B2531;
    border: 1px solid rgba(224, 216, 200, 0.25);
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    display: flex;
    flex-direction: column;
  }
  .zoom-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    padding: 12px 18px;
    background: #151E28;
    border-bottom: 1px solid rgba(255, 253, 249, 0.12);
    color: #FFFDF9;
  }
  .zoom-title {
    font-family: var(--font-serif);
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 0.03em;
  }
  .zoom-pill {
    font-size: 13px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(84, 122, 94, 0.28);
    border: 1px solid rgba(134, 239, 172, 0.45);
    color: #DCFCE7;
  }
  .zoom-pill.late {
    background: rgba(200, 75, 49, 0.28);
    border-color: rgba(252, 165, 165, 0.5);
    color: #FEE2E2;
  }
  .zoom-pill.guest {
    background: rgba(184, 134, 45, 0.28);
    border-color: rgba(253, 224, 71, 0.5);
    color: #FEF3C7;
  }
  .zoom-stage {
    position: relative;
    background: #111821;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    cursor: pointer;
  }
  .zoom-stage img {
    width: 100%;
    max-height: calc(92vh - 70px);
    object-fit: contain;
    display: block;
  }
  .zoom-foot-tip {
    position: absolute;
    left: 14px;
    bottom: 14px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: rgba(21, 30, 40, 0.78);
    color: #E2E8F0;
    border: 1px solid rgba(255, 255, 255, 0.18);
    pointer-events: none;
  }

  /* ── Buttons & Inputs ── */
  .btn-row { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 14px; }
  button, .btn {
    font-family: var(--font-sans);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    border: 1px solid var(--line-strong);
    background: var(--paper);
    color: var(--ink);
    padding: 8px 15px;
    border-radius: 10px;
    cursor: pointer;
    font-size: 13.5px;
    font-weight: 600;
    text-decoration: none;
    transition: all 0.16s ease;
  }
  button:hover, .btn:hover {
    background: var(--washi-deep);
    transform: translateY(-1px);
  }
  button:active, .btn:active { transform: translateY(0); }
  button:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }

  button.primary {
    background: var(--indigo);
    border-color: var(--indigo);
    color: #FFFDF9;
  }
  button.primary:hover { background: #1B3049; border-color: #1B3049; }

  button.ok {
    background: var(--matcha);
    border-color: var(--matcha);
    color: #FFFDF9;
  }
  button.ok:hover { background: #43644C; border-color: #43644C; }

  button.danger {
    background: var(--shu-soft);
    border-color: #EBB5A8;
    color: var(--shu);
  }
  button.danger:hover { background: #F6DDD6; }

  button.sm { padding: 4px 10px; font-size: 12px; border-radius: 8px; }

  .form-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 10px;
    align-items: center;
  }
  input, select {
    font-family: var(--font-sans);
    background: #FFFFFF;
    border: 1px solid var(--line-strong);
    color: var(--ink);
    padding: 8px 11px;
    border-radius: 9px;
    font-size: 13.5px;
    outline: none;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }
  input:focus, select:focus {
    border-color: var(--indigo);
    box-shadow: 0 0 0 3px rgba(36, 62, 92, 0.1);
  }
  input[type="file"] {
    padding: 6px 8px;
    background: var(--washi);
    font-size: 12.5px;
    color: var(--ink-soft);
  }

  .sub-panel {
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px dashed var(--line);
  }
  .sub-title {
    font-size: 13.5px;
    font-weight: 700;
    color: var(--indigo);
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  /* ── Photo Recognize Preview ── */
  #recOut {
    margin-top: 12px;
    background: var(--washi);
    border: 1px solid var(--line-strong);
    border-radius: 12px;
    padding: 12px;
    display: none;
  }
  #recImg {
    width: 100%;
    max-height: 400px;
    object-fit: contain;
    border-radius: 9px;
    background: var(--washi);
    display: block;
    margin-bottom: 10px;
  }
  .rec-summary {
    font-size: 13px;
    color: var(--ink-soft);
    margin-bottom: 8px;
    font-weight: 600;
  }
  .rec-faces-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
    gap: 7px;
  }
  .rec-face-chip {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 9px;
    padding: 6px 9px;
    font-size: 12.5px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }

  /* ── Stats Grid ── */
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 14px;
  }
  @media (max-width: 540px) { .stats-grid { grid-template-columns: repeat(2, 1fr); } }
  .stat {
    background: var(--washi);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 12px 8px;
    text-align: center;
  }
  .stat .num {
    font-family: var(--font-serif);
    font-size: 26px;
    font-weight: 700;
    line-height: 1.15;
    color: var(--indigo);
  }
  .stat .lbl { font-size: 12px; color: var(--ink-soft); margin-top: 3px; }

  .mood-bars { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  .mood-chip {
    background: var(--matcha-soft);
    border: 1px solid #C8DEC9;
    color: #35523D;
    padding: 3px 11px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
  }

  .settings-grid {
    display: grid;
    grid-template-columns: 1.5fr 0.9fr 0.8fr auto;
    gap: 8px;
    align-items: end;
    padding-top: 12px;
    border-top: 1px dashed var(--line);
  }
  @media (max-width: 600px) { .settings-grid { grid-template-columns: 1fr 1fr; } }
  .field-lbl { display: block; font-size: 11px; color: var(--ink-soft); margin-bottom: 3px; font-weight: 600; }
  .settings-grid input { width: 100%; }

  /* ── Roster List (名冊) ── */
  .roster-tools {
    display: flex;
    gap: 8px;
    margin-bottom: 10px;
    align-items: center;
  }
  .roster-tools input { flex: 1; padding: 6px 10px; font-size: 13px; }
  .students-list {
    max-height: 360px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 7px;
    padding-right: 4px;
    scrollbar-gutter: stable;
  }
  .students-list::-webkit-scrollbar { width: 6px; }
  .students-list::-webkit-scrollbar-thumb { background: var(--line-strong); border-radius: 99px; }

  .stu-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--washi);
    padding: 8px 11px;
    border-radius: 10px;
    border: 1px solid var(--line);
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .stu-item:hover { background: #FBF9F4; border-color: var(--line-strong); }
  .stu-thumb {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    object-fit: cover;
    border: 2px solid var(--paper);
    box-shadow: 0 1px 4px rgba(0,0,0,0.12);
    background: var(--washi-deep);
    flex-shrink: 0;
  }
  .stu-name { font-weight: 700; font-size: 14px; color: var(--ink); }
  .stu-meta { font-size: 12px; color: var(--ink-soft); }

  /* ── Gallery Wall (紀錄牆) ── */
  .gallery { grid-column: 1 / -1; }
  .filter-pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .filter-btn {
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    background: var(--washi);
    border: 1px solid var(--line);
    color: var(--ink-soft);
  }
  .filter-btn.active {
    background: var(--indigo);
    border-color: var(--indigo);
    color: #FFFDF9;
  }
  .records-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(255px, 1fr));
    gap: 14px;
  }
  .rec-card {
    background: var(--washi);
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
    transition: transform 0.16s ease, box-shadow 0.16s ease;
  }
  .rec-card:hover { transform: translateY(-2px); box-shadow: var(--shadow-md); }
  .rec-card img {
    width: 100%;
    aspect-ratio: 4 / 3.2;
    object-fit: cover;
    display: block;
    background: #1C2321;
  }
  .rec-body { padding: 11px 13px; font-size: 13px; background: var(--paper); }

  .badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
  }
  .b-ok { background: var(--matcha-soft); color: #345A3E; border: 1px solid #C2DBC7; }
  .b-late { background: var(--shu-soft); color: var(--shu); border: 1px solid #EFC1B5; }
  .b-guest { background: var(--kitsune-soft); color: #8A6114; border: 1px solid #E7D29D; }

  .empty-state {
    grid-column: 1 / -1;
    text-align: center;
    padding: 36px 16px;
    color: var(--ink-soft);
    background: var(--washi);
    border: 1px dashed var(--line-strong);
    border-radius: 12px;
    font-size: 14px;
  }

  /* ── Toast Notification ── */
  #toast {
    position: fixed;
    bottom: 22px;
    right: 22px;
    background: var(--indigo);
    color: #FFFDF9;
    border-left: 4px solid var(--shu);
    padding: 11px 18px;
    border-radius: 10px;
    box-shadow: 0 12px 30px rgba(24, 34, 46, 0.25);
    font-size: 13.5px;
    font-weight: 500;
    display: none;
    z-index: 99;
    max-width: 380px;
  }
</style>
</head>
<body>

<div class="top-bar">
  <div class="top-inner">
    <div class="brand-wrap">
      <svg class="brand-icon" viewBox="0 0 128 128" aria-label="AI來點名 圖示">
        <defs>
          <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#FFFDF9"/>
            <stop offset="100%" stop-color="#EFE9DD"/>
          </linearGradient>
          <linearGradient id="indigoGrad" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#29486B"/>
            <stop offset="100%" stop-color="#1B314A"/>
          </linearGradient>
          <clipPath id="faceCircle">
            <circle cx="64" cy="64" r="28"/>
          </clipPath>
        </defs>
        <rect x="6" y="6" width="116" height="116" rx="28" fill="url(#bgGrad)" stroke="#243E5C" stroke-width="5.5"/>
        <g stroke="#243E5C" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" fill="none">
          <path d="M 24 41 V 26 H 39"/>
          <path d="M 89 26 H 104 V 41"/>
          <path d="M 24 87 V 102 H 39"/>
        </g>
        <circle cx="64" cy="64" r="28" fill="#EBF1F6"/>
        <g clip-path="url(#faceCircle)">
          <circle cx="64" cy="54" r="11" fill="url(#indigoGrad)"/>
          <ellipse cx="64" cy="84" rx="20" ry="14" fill="url(#indigoGrad)"/>
          <circle cx="59.5" cy="53" r="2.2" fill="#FFFDF9"/>
          <circle cx="68.5" cy="53" r="2.2" fill="#FFFDF9"/>
          <path d="M 59 59.5 Q 64 63.2 69 59.5" fill="none" stroke="#FFFDF9" stroke-width="2.2" stroke-linecap="round"/>
        </g>
        <circle cx="64" cy="64" r="29" fill="none" stroke="#547A5E" stroke-width="3.8"/>
        <g transform="translate(75, 75)">
          <rect x="0" y="0" width="35" height="35" rx="9.5" fill="#C84B31" stroke="#F7F4EE" stroke-width="3.2"/>
          <text x="17.5" y="24.2" text-anchor="middle" font-family="'Segoe UI Black','Arial Black','Microsoft JhengHei',sans-serif" font-weight="900" font-size="18.5" letter-spacing="0.4" fill="#FFFDF9">AI</text>
        </g>
      </svg>
      <div>
        <h1 class="brand-title" id="courseTitle">AI來點名</h1>
        <div class="hw-meta">
          <span class="status-dot"></span>
          <span id="hwLine">載入 KL730 NPU 狀態中...</span>
        </div>
      </div>
    </div>
    <div class="header-actions">
      <span class="clock-pill" id="clockPill">--:--:--</span>
      <button onclick="syncTime()">同步系統時間</button>
      <a class="btn" href="/api/export.csv">匯出點名 CSV</a>
    </div>
  </div>
</div>

<main class="container">
  <section class="card">
    <div class="card-head">
      <h2>即時觀景窗</h2>
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
        <span class="kamon-tag" style="background:var(--matcha-soft);color:#345A3E;border-color:#C2DBC7"><span class="status-dot" style="margin-right:5px"></span>即時串流中</span>
        <span class="kamon-tag">KL730 NPU × ArcFace 200E</span>
      </div>
    </div>
    <div class="stream-frame" onclick="openZoomAndCheckin()" title="點一下放大畫面並立即簽到">
      <img id="liveStreamImg" src="/stream.mjpg" alt="KNEO Live Stream" />
      <span class="stream-zoom-hint">點一下放大鏡頭並簽到</span>
    </div>
    <div class="btn-row">
      <button class="ok" onclick="manualCheckin()">立即拍照簽到</button>
      <button class="primary" onclick="enrollLive()">以鏡頭人臉快速建檔</button>
    </div>

    <div class="sub-panel">
      <div class="sub-title">
        <span>新增人臉建檔</span>
        <span style="font-size:11.5px;color:var(--ink-soft);font-weight:400">自動增強角度與光線樣本</span>
      </div>
      <div class="form-row">
        <input id="enrollName" placeholder="姓名（選填，例：王小明）" style="flex:1.2;min-width:150px" />
        <input id="enrollCode" placeholder="學號（選填，例：S011）" style="flex:1;min-width:175px" />
      </div>
      <div class="form-row">
        <input id="enrollPhotoFile" type="file" accept="image/*" style="flex:1;min-width:200px" />
        <button onclick="enrollFromFile()">上傳照片建檔</button>
      </div>
    </div>

    <div class="sub-panel">
      <div class="sub-title">
        <span>相片辨識驗測（支援單人與多人合照）</span>
        <span style="font-size:11.5px;color:var(--ink-soft);font-weight:400">即時標記辨識人物與分數</span>
      </div>
      <div class="form-row">
        <input id="recPhotoFile" type="file" accept="image/*" style="flex:1;min-width:200px" />
        <button id="recBtn" class="primary" onclick="recognizePhoto()">開始圖片辨識</button>
      </div>
      <div id="recOut">
        <img id="recImg" alt="Recognized Result" />
        <div class="rec-summary" id="recSummary"></div>
        <div class="rec-faces-grid" id="recList"></div>
      </div>
    </div>
  </section>

  <div style="display:flex;flex-direction:column;gap:20px">
    <section class="card">
      <div class="card-head">
        <h2>今日出勤與情緒統計</h2>
        <span class="kamon-tag" id="dateTag">本日紀錄</span>
      </div>
      <div class="stats-grid" style="grid-template-columns:repeat(5,1fr)">
        <div class="stat"><div class="num" id="stTotal">0</div><div class="lbl">今日簽到</div></div>
        <div class="stat"><div class="num" style="color:var(--matcha)" id="stOntime">0</div><div class="lbl">準時</div></div>
        <div class="stat"><div class="num" style="color:var(--shu)" id="stLate">0</div><div class="lbl">遲到</div></div>
        <div class="stat"><div class="num" style="color:var(--kitsune)" id="stGuest">0</div><div class="lbl">訪客</div></div>
        <div class="stat"><div class="num" style="color:var(--indigo)" id="stReg">0</div><div class="lbl">名冊人數</div></div>
      </div>
      <div class="mood-bars" id="moodBars"></div>

      <div class="settings-grid">
        <div>
          <label class="field-lbl" for="setCourse">課程名稱</label>
          <input id="setCourse" placeholder="課程名稱" />
        </div>
        <div>
          <label class="field-lbl" for="setCutoff">遲到時間</label>
          <input id="setCutoff" placeholder="09:10" />
        </div>
        <div>
          <label class="field-lbl" for="setThresh">辨識門檻</label>
          <input id="setThresh" placeholder="0.46" title="相似度比對門檻 (建議 0.44~0.50)" />
        </div>
        <button class="primary" onclick="saveSettings()">套用設定</button>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>已建檔人員名冊</h2>
        <span class="kamon-tag" id="rosterCount">0 位</span>
      </div>
      <div class="roster-tools">
        <input id="stuSearch" placeholder="搜尋姓名或學號..." oninput="renderStudents()" />
      </div>
      <div class="students-list" id="studentsList"></div>
    </section>
  </div>

  <section class="card gallery">
    <div class="card-head">
      <h2>簽到影像與心情紀錄牆</h2>
      <div class="filter-pills">
        <button class="filter-btn active" onclick="setRecFilter('ALL', this)">全部</button>
        <button class="filter-btn" onclick="setRecFilter('準時', this)">準時</button>
        <button class="filter-btn" onclick="setRecFilter('遲到', this)">遲到</button>
        <button class="filter-btn" onclick="setRecFilter('訪客打卡', this)">訪客</button>
      </div>
    </div>
    <div class="records-grid" id="recordsGrid"></div>
  </section>
</main>

<div id="camZoomModal" class="zoom-modal" onclick="if(event.target===this) closeZoomModal()">
  <div class="zoom-shell">
    <div class="zoom-bar">
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
        <span class="zoom-title">AI來點名 · 放大簽到視窗</span>
        <span id="zoomStatusPill" class="zoom-pill">連線即時鏡頭並準備簽到中...</span>
      </div>
      <div style="display:flex;align-items:center;gap:8px">
        <button class="ok sm" onclick="manualCheckin(true)">再次拍照簽到</button>
        <button class="danger sm" onclick="closeZoomModal()">✕ 縮小返回 (ESC)</button>
      </div>
    </div>
    <div class="zoom-stage" onclick="manualCheckin(true)" title="點擊畫面可再次拍照簽到">
      <img id="zoomCamImg" alt="KNEO Enlarged Camera" />
      <span class="zoom-foot-tip">人名、簽到狀態與心情直接顯示於人物身上 · 點擊畫面可再次簽到</span>
    </div>
  </div>
</div>

<div id="toast"></div>

<script>
let _lastState = null;
let _recFilter = 'ALL';

function toast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(window._tt);
  window._tt = setTimeout(() => { t.style.display = 'none'; }, 3600);
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  return await r.json();
}

function esc(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function setRecFilter(mode, btn) {
  _recFilter = mode;
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderRecords();
}

function renderStudents() {
  if (!_lastState) return;
  const q = (document.getElementById('stuSearch').value || '').trim().toLowerCase();
  const sl = document.getElementById('studentsList');
  const filtered = (_lastState.students || []).filter(st =>
    !q || String(st.name).toLowerCase().includes(q) || String(st.student_code).toLowerCase().includes(q)
  );
  document.getElementById('rosterCount').textContent = `${(_lastState.students || []).length} 位`;
  const sig = q + '|' + filtered.map(s => `${s.id}:${s.name}:${s.student_code}:${s.sample_count}`).join(',');
  if (sl.dataset.sig === sig) return;
  sl.dataset.sig = sig;
  sl.innerHTML = '';
  if (!filtered.length) {
    sl.innerHTML = `<div style="text-align:center;padding:24px;color:var(--ink-soft);font-size:13px">查無符合條件的人員</div>`;
    return;
  }
  filtered.forEach(st => {
    const div = document.createElement('div');
    div.className = 'stu-item';
    div.innerHTML = `
      <div style="display:flex;align-items:center;gap:10px;min-width:0">
        <img src="/api/student_thumb/${st.id}" alt="${esc(st.name)}" class="stu-thumb" onerror="this.style.display='none'" />
        <div style="min-width:0">
          <div class="stu-name">${esc(st.name)}</div>
          <div class="stu-meta">${esc(st.student_code)} · ${st.sample_count} 組特徵向量</div>
        </div>
      </div>
      <div style="display:flex;gap:6px;flex-shrink:0">
        <button class="sm" onclick="renameStu(${st.id}, '${esc(st.name)}', '${esc(st.student_code)}')">改名</button>
        <button class="sm danger" onclick="delStu(${st.id})">刪除</button>
      </div>`;
    sl.appendChild(div);
  });
}

function renderRecords() {
  if (!_lastState) return;
  const rg = document.getElementById('recordsGrid');
  const rows = (_lastState.records || []).filter(r => _recFilter === 'ALL' || r.status === _recFilter);
  const sig = _recFilter + '|' + rows.map(r => r.id).join(',');
  if (rg.dataset.sig === sig) return;
  rg.dataset.sig = sig;
  rg.innerHTML = '';
  if (!rows.length) {
    rg.innerHTML = `<div class="empty-state">尚無符合條件的簽到紀錄，站在鏡頭前或點擊「立即拍照簽到」即可建立紀錄。</div>`;
    return;
  }
  rows.forEach(r => {
    const cls = r.status === '準時' ? 'b-ok' : (r.status === '遲到' ? 'b-late' : 'b-guest');
    const card = document.createElement('div');
    card.className = 'rec-card';
    card.innerHTML = `
      <img src="/photos/${encodeURIComponent(r.card_photo)}" alt="${esc(r.student_name)}" />
      <div class="rec-body">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;gap:6px">
          <b style="font-size:14px">${esc(r.student_name)} <span style="color:var(--ink-soft);font-weight:500;font-size:12px">(${esc(r.student_code)})</span></b>
          <span class="badge ${cls}">${esc(r.status)}</span>
        </div>
        <div style="font-size:12.5px">心情：<b>${esc(r.mood_zh)}</b> · 信心 ${Math.round((r.mood_conf||0)*100)}%</div>
        <div style="color:var(--ink-soft);font-size:12px;margin-top:2px">時間：${esc(r.checkin_time)}</div>
        <div style="margin-top:8px;padding-top:7px;border-top:1px dashed var(--line);display:flex;justify-content:space-between;align-items:center">
          <a style="color:var(--indigo);font-size:12px;font-weight:600;text-decoration:none" href="/photos/${encodeURIComponent(r.raw_photo)}" target="_blank">檢視原始相片 ↗</a>
          <button class="sm" onclick="delRec(${r.id})">刪除</button>
        </div>
      </div>`;
    rg.appendChild(card);
  });
}

async function refresh() {
  try {
    const s = await api('/api/state');
    _lastState = s;
    document.getElementById('courseTitle').textContent = s.settings.course_name || 'AI來點名';
    document.getElementById('hwLine').textContent = `${s.telemetry} · ${s.fps.toFixed(1)} FPS · 門檻 ${s.settings.match_threshold || '0.46'}`;
    document.getElementById('clockPill').textContent = s.board_time;
    document.getElementById('dateTag').textContent = s.stats.date || '本日紀錄';
    document.getElementById('stTotal').textContent = s.stats.total_checkins;
    document.getElementById('stOntime').textContent = s.stats.ontime;
    document.getElementById('stLate').textContent = s.stats.late;
    document.getElementById('stGuest').textContent = s.stats.guest || 0;
    document.getElementById('stReg').textContent = s.stats.registered_students;

    if (!document.getElementById('setCourse').matches(':focus')) {
      document.getElementById('setCourse').value = s.settings.course_name || '';
    }
    if (!document.getElementById('setCutoff').matches(':focus')) {
      document.getElementById('setCutoff').value = s.settings.cutoff_time || '09:10';
    }
    if (!document.getElementById('setThresh').matches(':focus')) {
      document.getElementById('setThresh').value = s.settings.match_threshold || '0.46';
    }

    const mb = document.getElementById('moodBars');
    mb.innerHTML = '';
    const mc = s.stats.mood_counts || {};
    const mkeys = Object.keys(mc);
    if (mkeys.length) {
      mkeys.forEach(k => {
        const span = document.createElement('span');
        span.className = 'mood-chip';
        span.textContent = `${k} ${mc[k]}`;
        mb.appendChild(span);
      });
    } else {
      mb.innerHTML = `<span style="font-size:12px;color:var(--ink-soft)">尚無今日心情分佈統計</span>`;
    }

    renderStudents();
    renderRecords();
  } catch (e) {}
}

function fileToB64(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(String(r.result).split(',')[1] || '');
    r.onerror = rej;
    r.readAsDataURL(file);
  });
}

let _checkinBusy = false;

async function manualCheckin(fromZoom = false) {
  if (_checkinBusy) return;
  _checkinBusy = true;
  const pill = document.getElementById('zoomStatusPill');
  if (fromZoom && pill) {
    pill.className = 'zoom-pill';
    pill.textContent = '辨識人臉與心情並簽到中...';
  }
  try {
    const res = await api('/api/checkin', { method: 'POST' });
    toast(res.ok ? `簽到完成：${res.message}` : `無法簽到：${res.error}`);
    if (pill) {
      if (res.ok && res.record) {
        const r = res.record;
        const pct = Math.round((r.mood_conf || 0) * 100);
        pill.className = 'zoom-pill' + (r.status === '遲到' ? ' late' : (r.status === '訪客打卡' ? ' guest' : ''));
        pill.textContent = `✓ ${r.student_name} (${r.student_code}) · ${r.status} · 心情：${r.mood_zh} (${pct}%)`;
      } else if (!res.ok) {
        pill.className = 'zoom-pill late';
        pill.textContent = `無法簽到：${res.error || '請確認鏡頭連線'}`;
      }
    }
    refresh();
  } finally {
    _checkinBusy = false;
  }
}

function openZoomAndCheckin() {
  const modal = document.getElementById('camZoomModal');
  const liveImg = document.getElementById('liveStreamImg');
  const zoomImg = document.getElementById('zoomCamImg');
  if (liveImg) liveImg.src = '';
  if (zoomImg) zoomImg.src = '/cam_stream.mjpg?t=' + Date.now();
  if (modal) modal.classList.add('open');
  manualCheckin(true);
}

function closeZoomModal() {
  const modal = document.getElementById('camZoomModal');
  if (!modal || !modal.classList.contains('open')) return;
  modal.classList.remove('open');
  const zoomImg = document.getElementById('zoomCamImg');
  const liveImg = document.getElementById('liveStreamImg');
  if (zoomImg) zoomImg.src = '';
  if (liveImg) liveImg.src = '/stream.mjpg?t=' + Date.now();
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeZoomModal();
});

async function enrollLive() {
  const name = document.getElementById('enrollName').value.trim();
  const code = document.getElementById('enrollCode').value.trim();
  const res = await api('/api/enroll', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, student_code: code})
  });
  toast(res.ok ? `已建立人臉檔案：${res.student.name} (${res.student.student_code})` : `建檔失敗：${res.error}`);
  refresh();
}

async function enrollFromFile() {
  const fileEl = document.getElementById('enrollPhotoFile');
  if (!fileEl.files || !fileEl.files[0]) { toast('請先選擇一張清晰人臉相片'); return; }
  const b64 = await fileToB64(fileEl.files[0]);
  const name = document.getElementById('enrollName').value.trim();
  const code = document.getElementById('enrollCode').value.trim();
  const resp = await api('/api/enroll_photo', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, student_code: code, image_b64: b64})
  });
  toast(resp.ok ? `相片建檔成功：${resp.student.name} (${resp.student.student_code})` : `建檔失敗：${resp.error}`);
  refresh();
}

async function recognizePhoto() {
  const fileEl = document.getElementById('recPhotoFile');
  if (!fileEl.files || !fileEl.files[0]) { toast('請先選擇要辨識的圖片'); return; }
  const btn = document.getElementById('recBtn');
  btn.disabled = true;
  btn.textContent = '辨識中...';
  toast('圖片正由 KL730 NPU 進行人臉辨識...');
  try {
    const b64 = await fileToB64(fileEl.files[0]);
    const resp = await api('/api/recognize_photo', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image_b64: b64})
    });
    if (!resp.ok) {
      toast(`辨識失敗：${resp.error}`);
      return;
    }
    document.getElementById('recOut').style.display = 'block';
    if (resp.annotated_b64) {
      document.getElementById('recImg').src = 'data:image/jpeg;base64,' + resp.annotated_b64;
    }
    const regCnt = resp.faces.filter(f => f.is_registered).length;
    document.getElementById('recSummary').textContent =
      `耗時 ${resp.elapsed_ms} ms · 共偵測 ${resp.faces.length} 張臉 · 命中 ${regCnt} 位已建檔人員（門檻 ${resp.threshold}）`;
    document.getElementById('recList').innerHTML = resp.faces.map(f => {
      const tag = f.is_registered
        ? `<span class="badge b-ok">${esc(f.name)} (${esc(f.student_code)})</span>`
        : `<span class="badge b-guest">訪客</span>`;
      return `<div class="rec-face-chip"><span>#${f.index} ${tag}</span><b>${(f.score * 100).toFixed(1)}%</b></div>`;
    }).join('');
    toast(`辨識完成（共 ${resp.faces.length} 人，認出 ${regCnt} 位）`);
  } finally {
    btn.disabled = false;
    btn.textContent = '開始圖片辨識';
  }
}

async function renameStu(id, oldName, oldCode) {
  const name = prompt('請輸入新姓名：', oldName);
  if (!name) return;
  const code = prompt('請輸入學號：', oldCode) || oldCode;
  await api(`/api/students/${id}/rename`, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, student_code: code})
  });
  toast('已更新人員名冊資料');
  refresh();
}

async function delStu(id) {
  if (!confirm('確定要刪除此人員與所有人臉向量樣本？')) return;
  await api(`/api/students/${id}/delete`, { method: 'POST' });
  toast('已移除該人員資料');
  refresh();
}

async function delRec(id) {
  await api(`/api/records/${id}/delete`, { method: 'POST' });
  toast('已刪除該筆簽到紀錄');
  refresh();
}

async function saveSettings() {
  const course_name = document.getElementById('setCourse').value.trim();
  const cutoff_time = document.getElementById('setCutoff').value.trim();
  const match_threshold = document.getElementById('setThresh').value.trim();
  await api('/api/settings', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({course_name, cutoff_time, match_threshold})
  });
  toast('已套用並儲存系統設定');
  refresh();
}

async function syncTime() {
  const res = await api('/api/sync_time', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({epoch_sec: Math.floor(Date.now() / 1000)})
  });
  toast(res.ok ? `時間已同步為：${res.board_time}` : `同步失敗：${res.error}`);
  refresh();
}

refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


class WebDashboardServer:
    def __init__(self, app_ctx: Any, host: str = "0.0.0.0", port: int = 8000) -> None:
        self.app = app_ctx
        self.host = host
        self.port = port
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._client_lock = threading.Lock()
        self.kiosk_clients = 0
        self.cam_clients = 0

    def start(self) -> None:
        app_ref = self.app
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, obj: Any, status: int = 200) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    return {}

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                p = parsed.path

                if p == "/" or p == "/index.html":
                    body = INDEX_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if p == "/api/state":
                    self._send_json(app_ref.get_web_state())
                    return

                if p.startswith("/api/student_thumb/"):
                    try:
                        sid = int(p.rsplit("/", 1)[-1])
                    except ValueError:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    stu = db.get_student(sid)
                    tpath = Path(stu["thumb_path"]) if stu and stu.get("thumb_path") else None
                    if not tpath or not tpath.exists() or not tpath.is_file():
                        sdir = db.FACES_DIR / f"student_{sid}"
                        cands = sorted(sdir.glob("face_*.jpg")) if sdir.exists() else []
                        tpath = cands[0] if cands else None
                    if not tpath or not tpath.exists():
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    data = tpath.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "max-age=300")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if p == "/api/export.csv":
                    recs = db.get_records(limit=2000)
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    writer.writerow(["ID", "學號", "姓名", "打卡時間", "日期", "出勤狀態", "心情標籤", "信心度", "照片檔名"])
                    for r in recs:
                        writer.writerow([
                            r["id"], r["student_code"], r["student_name"], r["checkin_time"],
                            r["date_str"], r["status"], r["mood_zh"], f"{float(r['mood_conf'])*100:.1f}%",
                            r["card_photo"],
                        ])
                    data = ("\ufeff" + buf.getvalue()).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", "attachment; filename=kneo_attendance.csv")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if p.startswith("/photos/"):
                    fname = Path(urllib.parse.unquote(p[len("/photos/"):])).name
                    fpath = db.PHOTOS_DIR / fname
                    if not fpath.exists() or not fpath.is_file():
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    data = fpath.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if p == "/stream.mjpg":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with server_ref._client_lock:
                        server_ref.kiosk_clients += 1
                    last_seq = -1
                    try:
                        while app_ref.running:
                            seq, jpg = app_ref.wait_next_kiosk_jpeg(last_seq, timeout=1.0)
                            if jpg is not None and seq != last_seq:
                                last_seq = seq
                                hdr = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                )
                                self.wfile.write(hdr + jpg + b"\r\n")
                                self.wfile.flush()
                    except Exception:
                        pass
                    finally:
                        with server_ref._client_lock:
                            server_ref.kiosk_clients = max(0, server_ref.kiosk_clients - 1)
                    return

                if p == "/cam_stream.mjpg":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with server_ref._client_lock:
                        server_ref.cam_clients += 1
                    last_seq = -1
                    try:
                        while app_ref.running:
                            seq, jpg = app_ref.wait_next_cam_jpeg(last_seq, timeout=1.0)
                            if jpg is not None and seq != last_seq:
                                last_seq = seq
                                hdr = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                )
                                self.wfile.write(hdr + jpg + b"\r\n")
                                self.wfile.flush()
                    except Exception:
                        pass
                    finally:
                        with server_ref._client_lock:
                            server_ref.cam_clients = max(0, server_ref.cam_clients - 1)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                p = urllib.parse.urlparse(self.path).path
                if p == "/api/checkin":
                    self._send_json(app_ref.trigger_manual_checkin())
                    return
                if p == "/api/enroll":
                    data = self._read_json()
                    self._send_json(app_ref.enroll_current_face(data.get("name"), data.get("student_code")))
                    return
                if p == "/api/enroll_photo":
                    data = self._read_json()
                    self._send_json(app_ref.enroll_from_base64(data.get("image_b64", ""), data.get("name"), data.get("student_code")))
                    return
                if p == "/api/recognize_photo":
                    data = self._read_json()
                    self._send_json(app_ref.recognize_from_base64(data.get("image_b64", "")))
                    return
                if p == "/api/settings":
                    data = self._read_json()
                    for k in ("course_name", "cutoff_time", "cooldown_sec", "strict_liveness"):
                        if k in data and str(data[k]).strip():
                            db.set_setting(k, str(data[k]).strip())
                    if "match_threshold" in data and str(data["match_threshold"]).strip():
                        try:
                            val = float(str(data["match_threshold"]).strip())
                            if 0.15 <= val <= 0.85:
                                db.set_setting("match_threshold", f"{val:.2f}")
                        except ValueError:
                            pass
                    app_ref.invalidate_db_cache()
                    self._send_json({"ok": True})
                    return
                if p == "/api/sync_time":
                    data = self._read_json()
                    try:
                        epoch = int(data.get("epoch_sec", 0))
                        if epoch > 1700000000:
                            subprocess.run(["date", "-s", f"@{epoch}"], check=True)
                            self._send_json({
                                "ok": True,
                                "board_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            })
                        else:
                            self._send_json({"ok": False, "error": "Invalid epoch"})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)})
                    return
                if p.startswith("/api/students/") and p.endswith("/rename"):
                    parts = p.strip("/").split("/")
                    sid = int(parts[2])
                    data = self._read_json()
                    ok = db.rename_student(sid, str(data.get("name", "")).strip(), str(data.get("student_code", "")).strip() or None)
                    app_ref.invalidate_db_cache()
                    self._send_json({"ok": ok})
                    return
                if p.startswith("/api/students/") and p.endswith("/delete"):
                    parts = p.strip("/").split("/")
                    sid = int(parts[2])
                    ok = app_ref.delete_student(sid)
                    self._send_json({"ok": ok})
                    return
                if p.startswith("/api/records/") and p.endswith("/delete"):
                    parts = p.strip("/").split("/")
                    rid = int(parts[2])
                    ok = db.delete_record(rid)
                    app_ref.invalidate_db_cache(refresh_today_map=True)
                    self._send_json({"ok": ok})
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
