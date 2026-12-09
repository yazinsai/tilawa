/**
 * Shared look of every blog widget, added to a post's page only when it embeds one. Builds on the page tokens in blog.ts
 * (--blue, --paper, --ink, --rule, --panel, --link...). Cobalt marks what is selected or done; amber (the site's --heat)
 * marks only mistakes. Accent text uses --tw-ink so it stays readable on dark paper, where raw cobalt is too dim.
 */
export const WIDGET_CSS = `
:root{--amber:#C26B16}
.tw-widget{--tw-accent:var(--blue);--tw-ink:var(--blue);--tw-tint:rgb(27 41 224/.06);--tw-amber-tint:rgb(194 107 22/.1);container-type:inline-size;border:1px solid var(--rule);border-radius:20px;background:var(--paper);color:var(--ink);overflow:hidden;font-size:16px;line-height:1.5}
@media (prefers-color-scheme:dark){:root{--amber:#FFA34D}.tw-widget{--tw-accent:#6b75ff;--tw-ink:var(--link);--tw-tint:rgb(154 161 255/.08);--tw-amber-tint:rgb(255 163 77/.12)}}
.prose>.tw-widget{margin-block:2.2em}
.prose .tw-head>*,.prose .tw-checklist>li{margin:0}
.tw-head{display:grid;gap:4px;padding:20px 22px 16px;border-bottom:1px solid var(--rule);background:var(--tw-tint)}
.tw-kicker{font-size:12px;font-weight:650;letter-spacing:.08em;text-transform:uppercase;color:var(--tw-ink)}
.prose .tw-title{font-size:22px;line-height:1.2}
.tw-sub{font-size:15px;color:var(--ink-2)}
.tw-mount:empty{display:none}
.tw-body{display:grid;grid-template-columns:minmax(0,1fr);gap:18px;padding:20px 22px 22px}
.tw-controls{display:grid;grid-template-columns:minmax(0,1fr);gap:16px}
.tw-field{display:grid;gap:6px}
.tw-label{display:flex;justify-content:space-between;align-items:baseline;gap:12px;font-size:14px;font-weight:600}
.tw-val{font-variant-numeric:tabular-nums;color:var(--tw-ink);font-weight:650}
.tw-range{width:100%;height:28px;accent-color:var(--tw-accent);cursor:pointer}
.tw-input{width:100%;min-height:44px;padding:0 12px;border:1px solid var(--rule);border-radius:10px;background:var(--paper);color:var(--ink);font:inherit}
.tw-pills{display:flex;flex-wrap:wrap;gap:6px}
.tw-pill,.tw-btn,.tw-btn-secondary,.tw-copy,.tw-word-btn{font:inherit;cursor:pointer;-webkit-tap-highlight-color:transparent;transition:background-color .15s,border-color .15s,color .15s}
.tw-pill{min-height:40px;padding:0 16px;border:1px solid var(--rule);border-radius:999px;background:var(--paper);color:var(--ink);font-size:15px;font-weight:550}
.tw-pill:hover{border-color:var(--tw-accent)}
.tw-pill[aria-pressed=true]{background:var(--blue);border-color:var(--blue);color:var(--white)}
.tw-widget :focus-visible{outline:2px solid var(--tw-accent);outline-offset:2px}
.tw-btn,.tw-btn-secondary{display:inline-flex;align-items:center;justify-content:center;gap:8px;min-height:44px;padding:0 20px;border-radius:999px;font-size:15px;font-weight:650;border:1px solid var(--blue)}
.tw-btn{background:var(--blue);color:var(--white)}.tw-btn:hover{background:var(--blue-lit)}
.tw-btn-secondary{background:transparent;color:var(--tw-ink);border-color:var(--rule)}.tw-btn-secondary:hover{border-color:var(--tw-accent)}
.tw-btn:disabled,.tw-btn-secondary:disabled{opacity:.45;cursor:not-allowed}
.tw-grid-2,.tw-grid-3{display:grid;gap:12px;grid-template-columns:minmax(0,1fr)}
@container (min-width:440px){.tw-grid-2,.tw-grid-3{grid-template-columns:repeat(2,minmax(0,1fr))}}
@container (min-width:580px){.tw-grid-3{grid-template-columns:repeat(3,minmax(0,1fr))}}
.tw-stat{display:grid;gap:2px;padding:14px 16px;border-radius:14px;background:var(--panel)}
.tw-stat-num{font-size:clamp(24px,7cqi,32px);font-weight:650;font-stretch:86%;line-height:1.1;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.tw-stat-label{font-size:13px;color:var(--ink-2)}
.tw-bars{display:grid;gap:10px}
.tw-bar-row{display:grid;grid-template-columns:minmax(0,7.5em) minmax(0,1fr) auto;align-items:center;gap:10px;font-size:14px}
.tw-bar-row>:last-child{font-variant-numeric:tabular-nums;color:var(--ink-2);text-align:end}
.tw-bar-track{display:flex;height:10px;border-radius:999px;background:var(--panel);overflow:hidden}
.tw-bar-fill,.tw-bar-fill-alt{height:100%;min-width:0;transition:width .35s ease}
.tw-bar-fill{background:var(--tw-accent)}.tw-bar-fill-alt{background:var(--amber)}
.tw-callout,.tw-result{display:grid;gap:6px;padding:16px 18px;border-radius:12px;border-inline-start:4px solid var(--tw-accent);background:var(--tw-tint)}
.tw-callout.is-warn,.tw-result.is-warn{border-color:var(--amber);background:var(--tw-amber-tint)}
.tw-result strong{font-size:18px}
.tw-progress{font-size:14px;color:var(--ink-2);font-variant-numeric:tabular-nums}
.prose .tw-checklist{list-style:none;padding:0;display:grid;gap:8px}
.tw-check-item{display:flex;gap:12px;align-items:flex-start;padding:12px 14px;border:1px solid var(--rule);border-radius:12px;cursor:pointer}
.tw-check-item input{flex:none;width:20px;height:20px;margin-top:2px;accent-color:var(--tw-accent);cursor:pointer}
.tw-check-item:has(input:checked),.tw-check-item.is-checked{border-color:var(--tw-accent);background:var(--tw-tint)}
.tw-arabic{font-family:"IBM Plex Sans Arabic","Amiri Quran",serif;direction:rtl;unicode-bidi:isolate;font-size:26px;line-height:1.9;letter-spacing:0}
.tw-words{display:flex;flex-wrap:wrap;gap:8px;direction:rtl}
.tw-word-btn{min-height:44px;padding:2px 12px;border:1.5px solid var(--rule);border-radius:10px;background:var(--paper);color:var(--ink);font-family:"IBM Plex Sans Arabic","Amiri Quran",serif;font-size:22px;line-height:1.6;unicode-bidi:isolate}
.tw-word-btn:hover{border-color:var(--tw-accent)}
.tw-word-btn.is-done{background:var(--tw-tint);border-color:transparent;color:var(--tw-ink)}
.tw-word-btn.is-active{background:var(--blue);border-color:var(--blue);color:var(--white)}
.tw-word-btn.is-suspected{border-style:dashed;border-color:var(--amber)}
.tw-word-btn.is-missed{border-color:var(--amber);background:var(--tw-amber-tint);text-decoration:line-through;text-decoration-color:var(--amber)}
.tw-word-btn.is-extra{border-style:dashed;border-color:var(--amber);color:var(--ink-2)}
.tw-word-btn.is-wrong{border-color:var(--amber);background:var(--tw-amber-tint);text-decoration:underline wavy var(--amber);text-underline-offset:6px}
.tw-code{position:relative;border-radius:12px;background:#14151a;color:#ececf0}
.prose .tw-code pre{margin:0;padding:48px 16px 16px;background:none!important;color:inherit;border-radius:0;font:13px/1.65 var(--mono);overflow-x:auto}
.prose .tw-code code{background:none;padding:0;font-size:inherit}
.tw-copy{position:absolute;top:8px;inset-inline-end:8px;min-height:32px;padding:0 12px;border:1px solid #3a3b44;border-radius:8px;background:#1d1e24;color:#ececf0;font-size:13px;font-weight:600}
.tw-copy:hover{border-color:#9aa1ff}
.tw-note{font-size:13px;line-height:1.5;color:var(--ink-2)}
@media (prefers-color-scheme:dark){.tw-code{background:var(--panel)}}
@container (max-width:400px){.tw-head{padding:16px 16px 14px}.tw-body{padding:16px}.tw-bar-row{grid-template-columns:minmax(0,1fr) auto}.tw-bar-row .tw-bar-track{grid-column:1/-1;grid-row:2}}
@media (prefers-reduced-motion:reduce){.tw-widget *{transition:none!important;animation:none!important}}
`;
