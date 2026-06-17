import json
from plotly.offline import plot
import pandas as pd

def build_dashboard_html(figures: dict, insights_html: str, meta: dict, source_frame: pd.DataFrame) -> str:
        panels = []
        panels.append(f"<section class='panel insights' style='grid-column: 1 / -1;'><h2>Auto Insights</h2>{insights_html}</section>")
        
        for idx, (key, val) in enumerate(figures.items(), start=1):
            title = key.replace("_", " ").title()
            # config for responsive
            plot_div = plot(val, include_plotlyjs=False, output_type='div', config={'responsive': True})
            panels.append(
                f"<section class='panel chart-panel' data-page='1' data-chart-id='{idx}' data-order='{idx}' data-title='{title}' data-chart-key='{key}'>"
                f"<h2>{title}</h2><div class='plot-container'>{plot_div}</div></section>"
            )

        # Data table
        table_html = source_frame.head(200).to_html(classes='data-table', index=False)
        data_panel = f"<section class='panel data-panel' style='grid-column: 1 / -1;'><h2>Raw Data Preview (Top 200)</h2><div class='table-container'>{table_html}</div></section>"
        panels.append(data_panel)

        n_classes = meta.get('n_labels', '?')
        n_rows = meta.get('n_rows', '?')
        n_features = meta.get('n_features', '?')

        dataset_options = meta.get('dataset_options') or []
        source_path = meta.get('source_path') or ''
        dataset_option_tags = []
        for path in dataset_options:
            selected = " selected" if path == source_path else ""
            dataset_option_tags.append(f"<option value='{path}'{selected}>{path}</option>")
        dataset_select_html = ""
        if dataset_option_tags:
            dataset_select_html = (
                "<div class='data-control'>"
                "<label for='dataset-select'>Dataset</label>"
                f"<select id='dataset-select'>{''.join(dataset_option_tags)}</select>"
                "</div>"
            )

        # Dropdown 

        filter_columns = meta.get('filter_columns') or []
        filter_column_options = ["<option value=''>All</option>"]
        for col in filter_columns:
            filter_column_options.append(f"<option value='{col}'>{col}</option>")

        sort_columns = meta.get('sort_columns') or []
        sort_column_options = ["<option value=''>None</option>"]
        for col in sort_columns:
            sort_column_options.append(f"<option value='{col}'>{col}</option>")

        filter_values_json = json.dumps(meta.get('filter_values') or {}, ensure_ascii=True)
        selected_filter_col = meta.get('filter_column') or ''
        selected_filter_val = meta.get('filter_value') or ''
        selected_sort_col = meta.get('sort_column') or ''
        selected_sort_dir = (meta.get('sort_direction') or 'asc').lower()
        projection_name = meta.get('projection') or 'tsne'
        default_filter_col_js = json.dumps(selected_filter_col, ensure_ascii=True)
        default_filter_val_js = json.dumps(selected_filter_val, ensure_ascii=True)
        default_sort_col_js = json.dumps(selected_sort_col, ensure_ascii=True)
        default_sort_dir_js = json.dumps(selected_sort_dir, ensure_ascii=True)
        default_source_js = json.dumps(source_path or "", ensure_ascii=True)
        default_projection_js = json.dumps(projection_name, ensure_ascii=True)

        html = f"""
<!doctype html>
<html>
<head>
    <meta charset='utf-8'/>
    <meta name='viewport' content='width=device-width,initial-scale=1'/>
    <title>Visualizer</title>
    <script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>
    <style>
        :root{{--bg:#f7f9fb;--card:#fff;--ink:#1e2732;--muted:#5b6b76;--accent:#0b7285}}
        body{{font-family:Segoe UI,Arial,Helvetica;background:var(--bg);color:var(--ink);margin:0;padding:24px;overflow-x:hidden}}
        .container{{max-width:1400px;margin:0 auto;width:100%}}
        .topbar{{display:flex;gap:12px;align-items:center;margin-bottom:18px;flex-wrap:wrap}}
        .chip{{padding:10px 14px;border-radius:12px;color:#fff;font-weight:700;box-shadow:0 6px 18px rgba(11,114,133,0.08)}}
        .chip.classes{{background:linear-gradient(90deg,#0b7285,#0e7a6a)}}
        .chip.rows{{background:linear-gradient(90deg,#2a9d8f,#4fb286)}}
        .chip.cols{{background:linear-gradient(90deg,#1f77b4,#4b8be6)}}
        .hero{{background:linear-gradient(140deg, rgba(11,114,133,0.92), rgba(13,84,148,0.9));color:#fff;padding:16px;border-radius:12px;margin-bottom:18px}}

        .data-controls{{display:flex;gap:12px;align-items:flex-end;flex-wrap:wrap;margin:6px 0 12px}}
        .data-control{{min-width:200px;flex:1}}
        .data-control label{{display:block;font-size:0.85rem;color:var(--muted);margin-bottom:6px;font-weight:600}}
        .data-control select{{width:100%;padding:8px 10px;border:1px solid #cdd8e0;border-radius:10px;background:#fff;font-size:0.92rem}}
        .data-control button{{width:100%;padding:9px 12px;border:none;border-radius:10px;background:var(--accent);color:#fff;font-weight:700;cursor:pointer}}
        .action-link{{width:100%;padding:9px 12px;border-radius:10px;background:#3f4f67;color:#fff;font-weight:700;text-decoration:none;display:inline-flex;align-items:center;justify-content:center}}
        .action-link:hover{{background:#324056}}
        .data-note{{font-size:0.82rem;color:var(--muted);margin-top:4px}}

        .chatbot{{position:fixed;right:22px;bottom:22px;z-index:1200;display:flex;flex-direction:column;align-items:flex-end;gap:8px}}
        .chatbot-toggle{{display:flex;align-items:center;gap:8px;border:none;border-radius:999px;padding:10px 16px;background:linear-gradient(135deg,#0b7285,#1f7aa9);color:#fff;font-weight:700;cursor:pointer;box-shadow:0 10px 24px rgba(15,23,42,0.35)}}
        .chatbot-toggle:focus{{outline:2px solid #38bdf8;outline-offset:2px}}
        .chatbot-dot{{width:10px;height:10px;border-radius:50%;background:#7dd3fc;box-shadow:0 0 0 5px rgba(125,211,252,0.25)}}
        .chatbot-panel{{width:min(360px, 90vw);background:#0f172a;border:1px solid #1e293b;border-radius:14px;box-shadow:0 18px 40px rgba(15,23,42,0.55);display:none;flex-direction:column;overflow:hidden}}
        .chatbot-panel.open{{display:flex}}
        .chatbot-header{{display:flex;align-items:center;justify-content:space-between;padding:10px 12px;background:#111827;border-bottom:1px solid #1e293b;font-weight:700;color:#e2e8f0}}
        .chatbot-close{{border:none;background:transparent;font-size:1.1rem;cursor:pointer;color:#94a3b8}}
        .chatbot-messages{{padding:12px;display:flex;flex-direction:column;gap:8px;max-height:320px;overflow-y:auto;background:#0b1220}}
        .chatbot-bubble{{padding:8px 10px;border-radius:10px;font-size:0.9rem;line-height:1.4;max-width:100%}}
        .chatbot-bubble.user{{align-self:flex-end;background:#1e293b;color:#e2e8f0}}
        .chatbot-bubble.bot{{align-self:flex-start;background:#0f172a;color:#cbd5f5;border:1px solid #1e293b}}
        .chatbot-form{{display:flex;gap:8px;padding:10px;border-top:1px solid #1e293b;background:#0f172a}}
        .chatbot-input{{flex:1;padding:8px 10px;border:1px solid #1e293b;border-radius:10px;font-size:0.92rem;background:#0b1220;color:#e2e8f0}}
        .chatbot-input::placeholder{{color:#64748b}}
        .chatbot-send{{border:none;border-radius:10px;padding:8px 12px;background:#38bdf8;color:#0b1220;font-weight:700;cursor:pointer}}
        .chatbot-send:hover{{background:#7dd3fc}}

        .sortbar{{display:flex;gap:12px;align-items:flex-end;margin:6px 0 12px;flex-wrap:wrap}}
        .sort-control{{min-width:220px}}
        .sort-control label{{display:block;font-size:0.85rem;color:var(--muted);margin-bottom:6px;font-weight:600}}
        .sort-control select{{width:100%;padding:8px 10px;border:1px solid #cdd8e0;border-radius:10px;background:#fff;font-size:0.92rem}}

        .dashboard-layout{{display:grid;grid-template-columns:240px 1fr;gap:16px;align-items:start}}
        .filter-panel{{background:var(--card);border-radius:10px;padding:12px;box-shadow:0 6px 20px rgba(30,44,68,0.08);position:sticky;top:20px;height:fit-content}}
        .filter-title{{font-weight:700;color:var(--ink);margin-bottom:8px}}
        .filter-search{{width:100%;padding:8px 10px;border:1px solid #cdd8e0;border-radius:10px;font-size:0.92rem;margin-bottom:8px}}
        .filter-actions{{display:flex;gap:8px;margin-bottom:10px}}
        .filter-actions button{{flex:1;padding:8px 10px;border:none;border-radius:8px;background:#3f4f67;color:#fff;font-weight:600;cursor:pointer}}
        .filter-actions button.primary{{background:var(--accent)}}
        .filter-list{{max-height:65vh;overflow:auto;display:flex;flex-direction:column;gap:6px}}
        .filter-item{{display:flex;align-items:center;gap:8px;font-size:0.88rem;color:var(--ink)}}
        .filter-item input{{accent-color:var(--accent)}}
        .dashboard-main{{min-width:0}}
        .empty-state{{display:none;padding:12px;color:var(--muted);text-align:center;background:#f1f4f8;border-radius:10px;margin-bottom:12px}}
        
        .pagination-controls {{display:flex;gap:10px;margin-bottom:20px;align-items:center;justify-content:center}}
        .pagination-btn {{padding:8px 16px;border:none;background:var(--accent);color:white;border-radius:6px;cursor:pointer;font-weight:600}}
        .pagination-btn:disabled {{background:#ccc;cursor:not-allowed}}
        .page-info {{font-weight:600;color:var(--ink)}}


        .grid{{display:grid;grid-template-columns:repeat(auto-fit, minmax(500px, 1fr));gap:16px;width:100%}}
        .panel{{background:var(--card);border-radius:10px;padding:16px;box-shadow:0 6px 20px rgba(30,44,68,0.08);min-height:300px;max-width:100%;overflow:hidden;box-sizing:border-box}}
        .panel h2{{margin:0 0 12px;font-size:1.1rem;color:var(--muted);border-bottom:1px solid #eee;padding-bottom:8px}}
        .plot-container {{width:100%;height:100%;min-height:400px}}
        
        .table-container {{max-height: 500px; overflow: auto; width: 100%;}}
        .data-table {{width: 100%; border-collapse: collapse; text-align: left; font-size: 0.9rem}}
        .data-table th {{background: #f1f4f8; position: sticky; top: 0; padding: 10px; border-bottom: 2px solid #cbd5e1; z-index: 10}}
        .data-table td {{padding: 8px 10px; border-bottom: 1px solid #e2e8f0; white-space: nowrap}}
        .data-table tr:hover {{background: #f8fafc}}
        
        @media (max-width:900px){{.dashboard-layout{{grid-template-columns:1fr}} .filter-panel{{position:static}} }}
        @media (max-width:768px){{.grid{{grid-template-columns:1fr}} .panel{{min-height:auto}} }}
    </style>
</head>
<body>
    <div class='container'>
        <section class='hero'>
            <h1 style='margin:0'>High-Dimensional Data Visualizer</h1>
            <div style='margin-top:8px;color:rgba(255,255,255,0.95)'>Dataset: {meta.get('dataset_name','(unknown)')}</div>
        </section>

        <div class='topbar' style='margin-top:12px'>
            <div class='chip classes'>Classes: {n_classes}</div>
            <div class='chip rows'>Rows: {n_rows}</div>
            <div class='chip cols'>Columns: {n_features}</div>
        </div>

        <div class='data-controls'>
            {dataset_select_html}
            <div class='data-control'>
                <label for='data-filter-col'>Filter column</label>
                <select id='data-filter-col'>
                    {''.join(filter_column_options)}
                </select>
            </div>
            <div class='data-control'>
                <label for='data-filter-val'>Filter value</label>
                <select id='data-filter-val'>
                    <option value=''>All</option>
                </select>
            </div>
            <div class='data-control'>
                <label for='data-sort-col'>Sort column</label>
                <select id='data-sort-col'>
                    {''.join(sort_column_options)}
                </select>
            </div>
            <div class='data-control'>
                <label for='data-sort-dir'>Sort order</label>
                <select id='data-sort-dir'>
                    <option value='asc'>Ascending</option>
                    <option value='desc'>Descending</option>
                </select>
            </div>
            <div class='data-control'>
                <label>&nbsp;</label>
                <button type='button' id='data-apply'>Apply data</button>
            </div>
            <div class='data-control'>
                <label>Compare two CSVs</label>
                <a class='action-link' id='compare-csvs-link' href='/compare'>Open compare</a>
            </div>
        </div>
        <div class='data-note' id='data-note'>Data filtering/sorting requires running the Flask web app.</div>

        <div class='sortbar'>
            <div class='sort-control'>
                <label for='sort-select'>Sort charts (X axis)</label>
                <select id='sort-select'>
                    <option value='original' selected>Original order</option>
                    <option value='title-asc'>Title A-Z</option>
                    <option value='title-desc'>Title Z-A</option>
                </select>
            </div>
        </div>

        <div class='dashboard-layout'>
            <aside class='filter-panel'>
                <div class='filter-title'>Filter charts (Y axis)</div>
                <input class='filter-search' id='filter-search' type='text' placeholder='Search charts...' />
                <div class='filter-actions'>
                    <button type='button' class='primary' id='filter-all'>All</button>
                    <button type='button' id='filter-none'>None</button>
                </div>
                <div class='filter-list' id='filter-list'></div>
            </aside>

            <section class='dashboard-main'>
                <div class="pagination-controls" id="pagination-controls">
                    <button class="pagination-btn" id="prev-btn" onclick="changePage(-1)">Previous</button>
                    <span class="page-info" id="page-info">Page 1</span>
                    <button class="pagination-btn" id="next-btn" onclick="changePage(1)">Next</button>
                </div>

                <div class='empty-state' id='empty-state'>No charts match the current filter.</div>

                <main class='grid' id='main-grid'>
                    {''.join(panels)}
                </main>
            </section>
        </div>
    </div>

    <div class='chatbot' aria-live='polite'>
        <button class='chatbot-toggle' id='chatbot-toggle' type='button' aria-expanded='false'>
            <span class='chatbot-dot'></span>
            How can I help?
        </button>
        <div class='chatbot-panel' id='chatbot-panel' aria-hidden='true'>
            <div class='chatbot-header'>
                Chatbot
                <button class='chatbot-close' id='chatbot-close' type='button' aria-label='Close chatbot'>x</button>
            </div>
            <div class='chatbot-messages' id='chatbot-messages'></div>
            <form class='chatbot-form' id='chatbot-form'>
                <input class='chatbot-input' id='chatbot-input' type='text' placeholder='Ask about PCA, t-SNE, UMAP...' autocomplete='off' />
                <button class='chatbot-send' type='submit'>Send</button>
            </form>
        </div>
    </div>

    <script>
        const panels = Array.from(document.querySelectorAll('.chart-panel'));
        const itemsPerPage = 6;
        let currentPage = 1;

        const sortSelect = document.getElementById('sort-select');
        const filterSearch = document.getElementById('filter-search');
        const filterList = document.getElementById('filter-list');
        const filterAllBtn = document.getElementById('filter-all');
        const filterNoneBtn = document.getElementById('filter-none');
        const emptyState = document.getElementById('empty-state');
        const datasetSelect = document.getElementById('dataset-select');
        const dataFilterCol = document.getElementById('data-filter-col');
        const dataFilterVal = document.getElementById('data-filter-val');
        const dataSortCol = document.getElementById('data-sort-col');
        const dataSortDir = document.getElementById('data-sort-dir');
        const dataApplyBtn = document.getElementById('data-apply');
        const dataNote = document.getElementById('data-note');
        const compareCsvsLink = document.getElementById('compare-csvs-link');
        const chatToggle = document.getElementById('chatbot-toggle');
        const chatPanel = document.getElementById('chatbot-panel');
        const chatClose = document.getElementById('chatbot-close');
        const chatMessages = document.getElementById('chatbot-messages');
        const chatForm = document.getElementById('chatbot-form');
        const chatInput = document.getElementById('chatbot-input');

        const filterValueMap = {filter_values_json};
        const defaultFilterCol = {default_filter_col_js};
        const defaultFilterVal = {default_filter_val_js};
        const defaultSortCol = {default_sort_col_js};
        const defaultSortDir = {default_sort_dir_js};
        const defaultSource = {default_source_js};
        const defaultProjection = {default_projection_js};

        function buildFilterList() {{
            if (!filterList) return;
            filterList.innerHTML = '';
            panels.forEach((panel, index) => {{
                const title = panel.dataset.title || panel.querySelector('h2')?.innerText || `Chart ${{index + 1}}`;
                panel.dataset.title = title;
                if (!panel.dataset.chartKey) {{
                    panel.dataset.chartKey = title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
                }}
                if (!panel.dataset.chartId) {{
                    panel.dataset.chartId = String(index + 1);
                }}
                const item = document.createElement('label');
                item.className = 'filter-item';
                const checkbox = document.createElement('input');
                checkbox.type = 'checkbox';
                checkbox.value = panel.dataset.chartId;
                checkbox.checked = true;
                const text = document.createElement('span');
                text.textContent = title;
                item.appendChild(checkbox);
                item.appendChild(text);
                filterList.appendChild(item);
            }});
        }}

        function updateFilterValueOptions() {{
            if (!dataFilterCol || !dataFilterVal) return;
            const col = dataFilterCol.value;
            const values = filterValueMap[col] || [];
            dataFilterVal.innerHTML = '';
            const allOpt = document.createElement('option');
            allOpt.value = '';
            allOpt.textContent = 'All';
            dataFilterVal.appendChild(allOpt);
            values.forEach((val) => {{
                const opt = document.createElement('option');
                opt.value = val;
                opt.textContent = val;
                dataFilterVal.appendChild(opt);
            }});
        }}

        function applyDataControls() {{
            if (window.location.protocol === 'file:') {{
                if (dataNote) {{
                    dataNote.textContent = 'Run the Flask web app to apply data filters and sorting.';
                }}
                return;
            }}
            const params = new URLSearchParams();
            const source = datasetSelect ? datasetSelect.value : defaultSource;
            if (source) params.set('source', source);
            if (dataFilterCol && dataFilterCol.value) params.set('filter_col', dataFilterCol.value);
            if (dataFilterVal && dataFilterVal.value) params.set('filter_val', dataFilterVal.value);
            if (dataSortCol && dataSortCol.value) params.set('sort_col', dataSortCol.value);
            if (dataSortDir && dataSortDir.value) params.set('sort_dir', dataSortDir.value);
            if (defaultProjection) params.set('projection', defaultProjection);
            window.location.href = '/regenerate?' + params.toString();
        }}

        function getCheckedIds() {{
            if (!filterList) return new Set();
            const checked = Array.from(filterList.querySelectorAll('input[type="checkbox"]'))
                .filter((cb) => cb.checked)
                .map((cb) => cb.value);
            return new Set(checked);
        }}

        function applyCheckboxSearchFilter(query) {{
            if (!filterList) return;
            const items = Array.from(filterList.querySelectorAll('.filter-item'));
            items.forEach((item) => {{
                const text = item.textContent.toLowerCase();
                item.style.display = text.includes(query) ? 'flex' : 'none';
            }});
        }}

        function getVisiblePanels() {{
            const query = (filterSearch?.value || '').trim().toLowerCase();
            const checkedIds = getCheckedIds();
            applyCheckboxSearchFilter(query);

            return panels.filter((panel) => {{
                const title = (panel.dataset.title || '').toLowerCase();
                const matchesQuery = !query || title.includes(query);
                const matchesCheck = checkedIds.size > 0 && checkedIds.has(panel.dataset.chartId);
                return matchesQuery && matchesCheck;
            }});
        }}

        function sortPanels(visiblePanels) {{
            const mode = sortSelect ? sortSelect.value : 'original';
            const sorted = visiblePanels.slice();
            if (mode === 'title-asc') {{
                sorted.sort((a, b) => (a.dataset.title || '').localeCompare(b.dataset.title || ''));
            }} else if (mode === 'title-desc') {{
                sorted.sort((a, b) => (b.dataset.title || '').localeCompare(a.dataset.title || ''));
            }} else {{
                sorted.sort((a, b) => Number(a.dataset.order || 0) - Number(b.dataset.order || 0));
            }}
            sorted.forEach((panel, idx) => {{
                panel.style.order = idx + 1;
            }});
            return sorted;
        }}

        function appendChatMessage(text, role) {{
            if (!chatMessages) return;
            const bubble = document.createElement('div');
            const cls = role === 'user' ? 'user' : 'bot';
            bubble.className = `chatbot-bubble ${{cls}}`;
            bubble.textContent = text;
            chatMessages.appendChild(bubble);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }}

        function setChatOpen(isOpen) {{
            if (!chatPanel || !chatToggle) return;
            chatPanel.classList.toggle('open', isOpen);
            chatPanel.setAttribute('aria-hidden', String(!isOpen));
            chatToggle.setAttribute('aria-expanded', String(isOpen));
            if (isOpen && chatInput) {{
                chatInput.focus();
            }}
        }}

        async function sendChatMessage(text) {{
            const message = (text || '').trim();
            if (!message) return;
            appendChatMessage(message, 'user');

            if (!chatMessages) return;
            const placeholder = document.createElement('div');
            placeholder.className = 'chatbot-bubble bot';
            placeholder.textContent = 'Thinking...';
            chatMessages.appendChild(placeholder);
            chatMessages.scrollTop = chatMessages.scrollHeight;

            if (window.location.protocol === 'file:') {{
                placeholder.textContent = 'Run the Flask web app to enable chat responses.';
                return;
            }}

            try {{
                const response = await fetch('/chat', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ message }}),
                }});
                const data = await response.json();
                placeholder.textContent = data.reply || 'No reply returned.';
            }} catch (err) {{
                placeholder.textContent = 'Chat service is unavailable right now.';
            }}
        }}

        function renderPage() {{
            if (panels.length === 0) {{
                document.getElementById('pagination-controls').style.display = 'none';
                if (emptyState) {{
                    emptyState.style.display = 'block';
                    emptyState.textContent = 'No charts available.';
                }}
                return;
            }}

            const visiblePanels = sortPanels(getVisiblePanels());
            const totalPages = Math.max(1, Math.ceil(visiblePanels.length / itemsPerPage));
            if (currentPage > totalPages) currentPage = totalPages;

            panels.forEach((panel) => {{
                panel.style.display = 'none';
            }});

            const startIndex = (currentPage - 1) * itemsPerPage;
            const endIndex = startIndex + itemsPerPage;
            visiblePanels.forEach((panel, index) => {{
                if (index >= startIndex && index < endIndex) {{
                    panel.style.display = 'block';
                    setTimeout(() => window.dispatchEvent(new Event('resize')), 100);
                }}
            }});

            document.getElementById('page-info').innerText = `Page ${{currentPage}} of ${{totalPages}}`;
            document.getElementById('prev-btn').disabled = currentPage === 1;
            document.getElementById('next-btn').disabled = currentPage === totalPages;

            const hasResults = visiblePanels.length > 0;
            document.getElementById('pagination-controls').style.display = hasResults ? 'flex' : 'none';
            if (emptyState) {{
                emptyState.style.display = hasResults ? 'none' : 'block';
            }}
        }}

        function changePage(direction) {{
            currentPage += direction;
            if (currentPage < 1) currentPage = 1;
            renderPage();
            window.scrollTo({{ top: 0, behavior: 'smooth' }});
        }}

        function setAllFilters(value) {{
            if (!filterList) return;
            const boxes = Array.from(filterList.querySelectorAll('input[type="checkbox"]'));
            boxes.forEach((box) => {{ box.checked = value; }});
        }}

        if (sortSelect) {{
            sortSelect.addEventListener('change', () => {{
                currentPage = 1;
                renderPage();
            }});
        }}

        if (dataFilterCol) {{
            dataFilterCol.addEventListener('change', () => {{
                updateFilterValueOptions();
            }});
        }}

        if (dataApplyBtn) {{
            dataApplyBtn.addEventListener('click', () => {{
                applyDataControls();
            }});
        }}

        if (datasetSelect) {{
            datasetSelect.addEventListener('change', () => {{
                if (dataFilterCol) dataFilterCol.value = '';
                updateFilterValueOptions();
                if (dataFilterVal) dataFilterVal.value = '';
            }});
        }}

        if (filterSearch) {{
            filterSearch.addEventListener('input', () => {{
                currentPage = 1;
                renderPage();
            }});
        }}

        if (filterList) {{
            filterList.addEventListener('change', () => {{
                currentPage = 1;
                renderPage();
            }});
        }}

        if (filterAllBtn) {{
            filterAllBtn.addEventListener('click', () => {{
                setAllFilters(true);
                currentPage = 1;
                renderPage();
            }});
        }}

        if (filterNoneBtn) {{
            filterNoneBtn.addEventListener('click', () => {{
                setAllFilters(false);
                currentPage = 1;
                renderPage();
            }});
        }}

        // Initial render
        document.addEventListener('DOMContentLoaded', () => {{
            buildFilterList();
            if (dataFilterCol) {{
                dataFilterCol.value = defaultFilterCol || '';
                updateFilterValueOptions();
                if (dataFilterVal && defaultFilterVal) {{
                    dataFilterVal.value = defaultFilterVal;
                }}
            }}
            if (dataSortCol) dataSortCol.value = defaultSortCol || '';
            if (dataSortDir) dataSortDir.value = defaultSortDir || 'asc';
            if (dataNote && window.location.protocol !== 'file:') {{
                dataNote.textContent = 'Apply to regenerate charts for the selected data filter/sort.';
            }}
            if (compareCsvsLink && window.location.protocol === 'file:') {{
                compareCsvsLink.style.display = 'none';
            }}

            if (chatToggle && chatPanel) {{
                chatToggle.addEventListener('click', () => {{
                    const isOpen = chatPanel.classList.contains('open');
                    setChatOpen(!isOpen);
                }});
            }}
            if (chatClose) {{
                chatClose.addEventListener('click', () => setChatOpen(false));
            }}
            if (chatForm) {{
                chatForm.addEventListener('submit', (event) => {{
                    event.preventDefault();
                    if (!chatInput) return;
                    const value = chatInput.value;
                    chatInput.value = '';
                    sendChatMessage(value);
                }});
            }}
            if (chatMessages) {{
                appendChatMessage('Hi! Ask me about PCA 2D, t-SNE, UMAP, outliers, filtering, or comparing datasets.', 'bot');
            }}

            renderPage();
            setTimeout(() => window.dispatchEvent(new Event('resize')), 500);
        }});
    </script>
</body>
</html>
"""
        return html
