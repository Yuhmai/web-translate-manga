# Manga Viet - Web dich truyen tranh

Ung dung dich manga/manhwa/manhua/comic tu URL chuong sang tieng Viet. Frontend dung Next.js App Router, TypeScript va Tailwind CSS; backend FastAPI dung SDK chinh thuc `google-genai` de nhan dien va dich cac vung chu trong anh.

Backend lay anh bang `httpx` va BeautifulSoup, co du phong Playwright cho trang render bang JavaScript. Anh duoc proxy kem `Referer` va `User-Agent`; URL noi bo va dia chi IP rieng bi chan de giam rui ro SSRF. OpenCV inpaint chi tren net chu goc de giu nen bong thoai/hoa tiet; Pillow can giua va dan chu tieng Viet trong bong thoai.

## Yeu cau

- Python 3.10 tro len
- Node.js 18.18 tro len
- Khoa Gemini API tu Google AI Studio

## Backend

Chay tu thu muc goc cua du an:

```powershell
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
```

Mo `backend\.env`, dien `GEMINI_API_KEY`. App thu `GEMINI_MODEL` (mac dinh `gemini-3.5-flash-lite`), retry loi qua tai tam thoi, roi lan luot thu cac model trong `GEMINI_FALLBACK_MODELS` (`gemini-3.1-flash-lite`, `gemini-3.5-flash`). Chi chuyen model voi loi 429/5xx; loi cau hinh khong bi che. `FRONTEND_ORIGIN` mac dinh la domain Render cua frontend nay; khi chay local, dat no thanh `http://localhost:3000`. Font TTF tieng Viet (vi du Be Vietnam Pro) co the dat trong `backend\fonts\`; neu khong co, backend thu dung font he thong. Dat `DEBUG_DRAW_BOXES=true` de ve khung do quanh `box_2d` tren anh dau ra khi kiem tra toa do; tat lai sau khi debug.

```powershell
uvicorn app.main:app --app-dir backend --reload --port 8000
```

Neu trang chuong khong co anh trong HTML tinh, cai Chromium cho Playwright:

```powershell
playwright install chromium
```

API docs: `http://localhost:8000/docs`.

## Deploy len Render

Repo co `render.yaml` de tao hai web service: Next.js frontend va FastAPI backend. Trong Render, chon **New > Blueprint**, ket noi repo GitHub va tao services tu Blueprint. Cac bien `GEMINI_API_KEY`, `FRONTEND_ORIGIN` va `NEXT_PUBLIC_API_URL` duoc de trong de nhap trong Render, khong luu khoa Gemini trong Git.

Blueprint mac dinh URL frontend/API theo ten service ben duoi. Neu Render cap URL khac, cap nhat cac bien moi truong tuong ung:

- Dat `NEXT_PUBLIC_API_URL` tren frontend bang URL backend, vi du `https://web-translate-manga-api.onrender.com`.
- Dat `FRONTEND_ORIGIN` tren backend bang URL frontend, vi du `https://web-translate-manga.onrender.com`.
- Dat `GEMINI_API_KEY` tren backend bang secret trong Render Dashboard.
- Redeploy ca frontend va backend sau khi cap nhat bien moi truong.

Blueprint hien dung free plan de thu nghiem; service free co the ngu khi khong co traffic va mat thoi gian khoi dong lai. Scraper thu HTML tinh truoc; fallback Playwright can cai Chromium tren moi truong deploy neu trang nguon chi render anh bang JavaScript.

Render huong dan deploy [Next.js](https://render.com/docs/deploy-nextjs-app) va [FastAPI](https://render.com/docs/deploy-fastapi). Khong commit file `backend/.env` hoac `frontend/.env.local`.

## Frontend

Mo terminal thu hai, chay tu thu muc goc:

```powershell
cd frontend
npm install
Copy-Item .env.local.example .env.local
npm run dev
```

Mo `http://localhost:3000`, dan URL chuong va tai chuong. Trong tuy chon dich, co the chon/nhap ngon ngu nguon, bat/tat dich SFX va them bang thuat ngu/xung ho; cac tuy chon nay duoc gui kem moi trang. Dung nut tung trang de dich rieng, hoac dich cac trang chua xu ly trong chuong. File `.env.local.example` dat `NEXT_PUBLIC_API_URL` thanh `http://localhost:8000`; neu khong cau hinh, frontend dung API Render cua du an. CORS backend co the cau hinh bang `FRONTEND_ORIGIN`.

Trang nguon co the chan scraping, yeu cau dang nhap, hoac render bang canvas/DRM. Ung dung khong vuot qua co che truy cap; ban dich AI va xoa chu tu dong co the can hieu dinh.
