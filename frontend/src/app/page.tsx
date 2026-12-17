"use client";

import { FormEvent, useMemo, useState } from "react";
import { ArrowLeft, ArrowRight, BookOpen, Check, ChevronDown, Languages, LoaderCircle, Sparkles } from "lucide-react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "https://web-translate-manga-api.onrender.com";

type PageItem = { index: number; image_url: string };
type Bubble = {
  id: number;
  box_2d: number[];
  placement_box_2d: number[];
  placement_polygon_2d: number[][];
  original_text: string;
  translated_text: string;
  is_sfx: boolean;
  is_narration: boolean;
  bg_color_hex: string;
  text_color_hex: string;
  source_text_color_hex: string;
  source_outline_color_hex: string;
};
type PageResult = {
  bubbles: Bubble[];
  image_base64: string;
  mime_type: string;
  rendered_bubble_count: number;
  render_id: string;
};

function isPageResult(value: unknown): value is PageResult {
  if (!value || typeof value !== "object") return false;
  const result = value as Record<string, unknown>;
  return (
    Array.isArray(result.bubbles) &&
    typeof result.image_base64 === "string" &&
    result.image_base64.length > 0 &&
    typeof result.mime_type === "string" &&
    result.mime_type === "image/png" &&
    typeof result.rendered_bubble_count === "number" &&
    result.rendered_bubble_count > 0 &&
    typeof result.render_id === "string" &&
    result.render_id.length > 0
  );
}

export default function Home() {
  const [chapterUrl, setChapterUrl] = useState("");
  const [pages, setPages] = useState<PageItem[]>([]);
  const [title, setTitle] = useState("");
  const [activePage, setActivePage] = useState(0);
  const [results, setResults] = useState<Record<number, PageResult>>({});
  const [busy, setBusy] = useState(false);
  const [loadingChapter, setLoadingChapter] = useState(false);
  const [error, setError] = useState("");
  const [showOriginal, setShowOriginal] = useState(false);
  const [sourceLang, setSourceLang] = useState("Tự nhận diện");
  const [translateSfx, setTranslateSfx] = useState(false);
  const [glossary, setGlossary] = useState("");

  const currentPage = pages[activePage];
  const translated = currentPage ? results[currentPage.index] : undefined;
  const translatedCount = Object.keys(results).length;
  const imageSrc = useMemo(() => {
    if (!currentPage) return "";
    return translated && !showOriginal
      ? `data:${translated.mime_type};base64,${translated.image_base64}`
      : `${API_URL}/api/proxy?url=${encodeURIComponent(currentPage.image_url)}&referer=${encodeURIComponent(chapterUrl)}`;
  }, [API_URL, chapterUrl, currentPage, showOriginal, translated]);

  async function loadChapter(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setLoadingChapter(true);
    setResults({});
    setPages([]);
    setTitle("");
    setActivePage(0);
    try {
      const response = await fetch(`${API_URL}/api/chapter?url=${encodeURIComponent(chapterUrl)}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Không thể tải chương truyện.");
      setTitle(data.title);
      setChapterUrl(data.referer || chapterUrl);
      setPages(data.pages);
      setActivePage(0);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Có lỗi khi tải chương.");
    } finally {
      setLoadingChapter(false);
    }
  }

  async function translatePage(page: PageItem): Promise<boolean> {
    setBusy(true);
    setError("");
    try {
      const response = await fetch(`${API_URL}/api/translate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_url: page.image_url,
          referer: chapterUrl,
          source_lang: sourceLang.trim() || "Tự nhận diện",
          translate_sfx: translateSfx,
          glossary,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Dịch trang thất bại.");
      if (!isPageResult(data)) {
        throw new Error("Backend không trả về ảnh đã dàn chữ. Vui lòng thử lại.");
      }
      setResults((previous) => ({ ...previous, [page.index]: data }));
      setShowOriginal(false);
      return true;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Có lỗi khi dịch trang.");
      return false;
    } finally {
      setBusy(false);
    }
  }

  async function translateAll() {
    for (const page of pages) {
      if (!results[page.index]) {
        setActivePage(page.index);
        if (!(await translatePage(page))) break;
      }
    }
  }

  return (
    <main className="min-h-screen">
      <header className="border-b border-black/10 bg-paper">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between px-6 py-5 lg:px-10">
          <a href="#" className="flex items-center gap-2 font-black tracking-tight">
            <span className="grid h-8 w-8 place-items-center rounded-lg bg-ink text-white"><BookOpen size={17} /></span>
            <span className="text-lg">manga<span className="text-accent">viet</span></span>
          </a>
          <div className="hidden items-center gap-2 rounded-full border border-black/10 bg-white/70 px-4 py-2 text-xs font-semibold text-black/60 sm:flex">
            <span className="h-2 w-2 rounded-full bg-emerald-500" /> GEMINI VISION · DỊCH AI
          </div>
        </div>
      </header>

      <section className="mx-auto grid max-w-[1440px] gap-10 px-6 py-10 lg:grid-cols-[minmax(0,1fr)_340px] lg:px-10 lg:py-14">
        <div>
          <div className="mb-8 max-w-2xl">
            <p className="mb-3 text-xs font-bold uppercase tracking-[0.2em] text-accent">Đọc truyện không rào cản</p>
            <h1 className="text-4xl font-black leading-[1.05] tracking-tight sm:text-6xl">Thế giới truyện,<br />nay đọc tiếng Việt.</h1>
            <p className="mt-4 max-w-xl text-sm leading-6 text-black/55 sm:text-base">Dán link chương truyện. Gemini nhận diện khung thoại, dịch và dàn chữ trực tiếp lên từng trang.</p>
          </div>

          <form onSubmit={loadChapter} className="mb-8 flex flex-col gap-2 rounded-2xl border border-black/10 bg-white p-2 shadow-sm sm:flex-row">
            <div className="flex min-w-0 flex-1 items-center gap-3 px-3">
              <span className="text-black/35"><Languages size={19} /></span>
              <input
                type="url"
                required
                value={chapterUrl}
                onChange={(event) => setChapterUrl(event.target.value)}
                placeholder="Dán URL chương truyện tại đây..."
                className="h-12 w-full min-w-0 bg-transparent text-sm outline-none placeholder:text-black/35"
                aria-label="URL chương truyện"
              />
            </div>
            <button disabled={loadingChapter} className="flex h-12 items-center justify-center gap-2 rounded-xl bg-ink px-6 text-sm font-bold text-white transition hover:bg-accent disabled:opacity-60">
              {loadingChapter ? <LoaderCircle size={17} className="animate-spin" /> : <Sparkles size={16} />}
              {loadingChapter ? "Đang lấy chương..." : "Tải chương"}
            </button>
          </form>

          {error && <div role="alert" className="mb-6 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">{error}</div>}

          {pages.length > 0 ? (
            <div className="overflow-hidden rounded-2xl border border-black/10 bg-white shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-black/10 px-4 py-3 sm:px-5">
                <div className="min-w-0">
                  <p className="truncate text-sm font-bold">{title}</p>
                  <p className="mt-0.5 text-xs text-black/45">Trang {activePage + 1} / {pages.length} · Đã dịch {translatedCount}</p>
                </div>
                <div className="flex items-center gap-2">
                  {translated && <button onClick={() => setShowOriginal(!showOriginal)} className="rounded-lg border border-black/10 px-3 py-2 text-xs font-semibold hover:bg-paper">{showOriginal ? "Bản dịch" : "Ảnh gốc"}</button>}
                  <button disabled={activePage === 0} onClick={() => { setActivePage((value) => value - 1); setShowOriginal(false); }} aria-label="Trang trước" className="grid h-9 w-9 place-items-center rounded-lg border border-black/10 disabled:opacity-30"><ArrowLeft size={16} /></button>
                  <button disabled={activePage >= pages.length - 1} onClick={() => { setActivePage((value) => value + 1); setShowOriginal(false); }} aria-label="Trang sau" className="grid h-9 w-9 place-items-center rounded-lg border border-black/10 disabled:opacity-30"><ArrowRight size={16} /></button>
                </div>
              </div>
              <div className="flex min-h-[420px] justify-center bg-[#eeece7] p-4 sm:p-8">
                {imageSrc ? <img key={translated && !showOriginal ? translated.render_id : currentPage.image_url} src={imageSrc} alt={`Trang ${activePage + 1}`} className="h-auto max-h-[78vh] w-auto max-w-full object-contain shadow-xl" /> : <div className="grid place-items-center text-sm text-black/40">Đang tải ảnh...</div>}
              </div>
              <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-5">
                <div className="flex items-center gap-2 text-xs text-black/50">
                  {translated ? <><Check size={15} className="text-emerald-600" /> Đã dàn chữ {translated.rendered_bubble_count} vùng</> : "Trang chưa được dịch"}
                </div>
                <button disabled={busy || Boolean(translated && !showOriginal)} onClick={() => currentPage && translatePage(currentPage)} className="flex h-10 items-center gap-2 rounded-lg bg-accent px-4 text-sm font-bold text-white hover:bg-[#d9573c] disabled:cursor-not-allowed disabled:opacity-50">
                  {busy ? <LoaderCircle size={16} className="animate-spin" /> : <Sparkles size={15} />}
                  {busy ? "Gemini đang dịch..." : translated ? (showOriginal ? "Dịch lại trang" : "Đã dịch trang") : "Dịch trang này"}
                </button>
              </div>
            </div>
          ) : (
            <div className="grid min-h-[360px] place-items-center rounded-2xl border border-dashed border-black/15 bg-white/45 p-8 text-center">
              <div className="max-w-sm">
                <div className="mx-auto mb-4 grid h-14 w-14 place-items-center rounded-2xl bg-white text-accent shadow-sm"><BookOpen size={24} /></div>
                <h2 className="font-bold">Chương truyện sẽ xuất hiện ở đây</h2>
                <p className="mt-2 text-sm leading-6 text-black/50">Dán link chương từ trang truyện công khai. Bạn có thể dịch từng trang hoặc cả chương.</p>
              </div>
            </div>
          )}
        </div>

        <aside className="space-y-5 lg:pt-[102px]">
          <div className="space-y-4 rounded-2xl border border-black/10 bg-white p-5">
            <div>
              <p className="text-xs font-semibold uppercase tracking-[0.16em] text-black/40">Tùy chọn dịch</p>
              <h2 className="mt-1 text-lg font-black">Ngôn ngữ & thuật ngữ</h2>
            </div>
            <label className="block text-xs font-semibold text-black/65">
              Ngôn ngữ nguồn
              <input
                value={sourceLang}
                onChange={(event) => setSourceLang(event.target.value)}
                placeholder="Tự nhận diện"
                className="mt-1.5 h-10 w-full rounded-lg border border-black/10 px-3 text-sm font-normal outline-none focus:border-accent"
              />
            </label>
            <label className="flex items-center gap-2 text-sm text-black/70">
              <input
                type="checkbox"
                checked={translateSfx}
                onChange={(event) => setTranslateSfx(event.target.checked)}
                className="h-4 w-4 accent-[#ef684d]"
              />
              Dịch hiệu ứng âm thanh (SFX)
            </label>
            <label className="block text-xs font-semibold text-black/65">
              Bảng thuật ngữ / xưng hô
              <textarea
                value={glossary}
                onChange={(event) => setGlossary(event.target.value)}
                maxLength={2000}
                rows={4}
                placeholder={"Ví dụ:\n주인공 = nhân vật chính\n형 = huynh"}
                className="mt-1.5 w-full resize-y rounded-lg border border-black/10 p-3 text-sm font-normal outline-none focus:border-accent"
              />
            </label>
          </div>
          <div className="rounded-2xl bg-ink p-5 text-white">
            <div className="flex items-start justify-between">
              <div><p className="text-xs font-semibold uppercase tracking-[0.16em] text-white/45">Quy trình</p><h2 className="mt-2 text-xl font-black">Bản dịch của bạn</h2></div>
              <span className="grid h-9 w-9 place-items-center rounded-xl bg-white/10 text-accent"><Sparkles size={18} /></span>
            </div>
            <div className="mt-6 space-y-4">
              {[["01", "Nhận diện vùng chữ", "Gemini Vision tìm thoại, dẫn truyện và chữ cần dịch."], ["02", "Dịch tự nhiên", "Giữ mạch truyện, xưng hô và bảng thuật ngữ."], ["03", "Dàn chữ lên ảnh", "Xóa chữ gốc và canh chữ Việt vừa vùng an toàn."]].map(([number, heading, detail]) => (
                <div key={number} className="flex gap-3">
                  <span className="pt-0.5 text-xs font-bold text-accent">{number}</span>
                  <div><p className="text-sm font-bold">{heading}</p><p className="mt-1 text-xs leading-5 text-white/50">{detail}</p></div>
                </div>
              ))}
            </div>
            {pages.length > 0 && (
              <button onClick={translateAll} disabled={busy || translatedCount === pages.length} className="mt-6 flex h-11 w-full items-center justify-center gap-2 rounded-xl bg-white text-sm font-bold text-ink hover:bg-[#f4c4b8] disabled:opacity-50">
                <Sparkles size={16} /> {translatedCount === pages.length ? "Đã dịch toàn bộ" : `Dịch toàn bộ · ${pages.length} trang`}
              </button>
            )}
          </div>
          {translated && (
            <details className="group rounded-2xl border border-black/10 bg-white p-5">
              <summary className="flex cursor-pointer list-none items-center justify-between text-sm font-bold">Văn bản nhận diện <ChevronDown size={16} className="transition group-open:rotate-180" /></summary>
              <div className="mt-4 space-y-3">
                {translated.bubbles.map((bubble) => <div key={bubble.id} className="border-t border-black/5 pt-3"><p className="text-xs text-black/40">{bubble.original_text || "SFX"}</p><p className="mt-1 text-sm font-medium">{bubble.translated_text}</p></div>)}
              </div>
            </details>
          )}
          <p className="px-1 text-xs leading-5 text-black/40">Ảnh được tải từ trang nguồn qua proxy. Chất lượng nhận diện và bản dịch phụ thuộc vào độ rõ của ảnh và cấu hình Gemini API.</p>
        </aside>
      </section>
      <footer className="border-t border-black/10 px-6 py-5 text-center text-xs text-black/40">Manga Việt · Bản dịch AI có thể cần hiệu đính thủ công.</footer>
    </main>
  );
}
