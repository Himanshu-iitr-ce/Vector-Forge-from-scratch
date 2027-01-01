const API_BASE = window.location.origin;


const seedInputsGroup = document.getElementById("seed-inputs");
const seedCountInput = document.getElementById("seed-count");
const seedDimInput = document.getElementById("seed-dim");

const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");

const operationSelect = document.getElementById("operation");
const vectorDataInput = document.getElementById("vector-data");
const executeBtn = document.getElementById("execute-operation");
const vectorCountEl = document.getElementById("vector-count");
const dbStatusEl = document.getElementById("database-status");
const operationOutput = document.getElementById("operation-output");

const nlistInput = document.getElementById("nlist");
const toleranceInput = document.getElementById("tolerance");
const maxIterInput = document.getElementById("max-iter");
const buildIndexBtn = document.getElementById("build-index");
const indexStatusEl = document.getElementById("index-status");

const searchSection = document.getElementById("search-section");
const queryInput = document.getElementById("query-input");
const strategySelect = document.getElementById("search-strategy");
const topKInput = document.getElementById("top-k");
const nprobeInput = document.getElementById("nprobe");
const searchBtn = document.getElementById("search-button");
const resultsContainer = document.getElementById("results-container");
const clearQueryBtn = document.getElementById("clear-query");




const placeholders = {
    add: '{"id": "vec_1", "vector": [0.1, 0.2, 0.3], "metadata": {"tag": "demo"}}',
    add_multiple: '{"vector_list": [{"id": "v1", "vector": [0.1, 0.2]}, {"id": "v2", "vector": [0.8, 0.9]}]}',
    seed: 'Random vector generator active — enter Number of Vectors and Dimensions above, then click Execute Operation.',
    search: 'Enter vector ID (e.g. vec_1)',
    delete: 'Enter vector ID to delete (e.g. vec_1)',
    empty: 'No input needed — click Execute to empty the database.'
};

operationSelect.addEventListener("change", () => {
    const op = operationSelect.value;
    const isSeed = op === "seed";

    // Enable seed inputs only when "seed" is selected; disable them otherwise
    seedInputsGroup.hidden = !isSeed;
    seedCountInput.disabled = !isSeed;
    seedDimInput.disabled = !isSeed;

    // Keep textarea visible, show the helper message, and disable typing during "seed" or "empty"
    vectorDataInput.value = "";
    vectorDataInput.placeholder = placeholders[op];
    vectorDataInput.disabled = isSeed || op === "empty";
});
vectorDataInput.placeholder = placeholders.add;


function setSearchUnlocked(isUnlocked) {
    if (isUnlocked) {
        searchSection.classList.remove("disabled-panel");
    } else {
        searchSection.classList.add("disabled-panel");
    }

    [queryInput, strategySelect, topKInput, nprobeInput, searchBtn, clearQueryBtn].forEach(
        el => (el.disabled = !isUnlocked)
    );
}

// --- VECTOR BROWSER ELEMENTS & TOGGLE ---
const toggleBrowserBtn = document.getElementById("toggle-browser");
const vectorBrowser = document.getElementById("vector-browser");
const vectorTableBody = document.getElementById("vector-table-body");
const browserBadge = document.getElementById("browser-badge");

toggleBrowserBtn.addEventListener("click", () => {
    const isHidden = vectorBrowser.hidden;
    vectorBrowser.hidden = !isHidden;
    toggleBrowserBtn.textContent = isHidden ? "Hide Stored Vectors" : "View Stored Vectors";
});

function renderVectorTable(vectorsObj) {
    const entries = Object.entries(vectorsObj || {});
    browserBadge.textContent = `${entries.length} ${entries.length === 1 ? "item" : "items"}`;

    if (entries.length === 0) {
        vectorTableBody.innerHTML = `
            <tr>
                <td colspan="4" class="empty-table">No vectors stored yet.</td>
            </tr>`;
        return;
    }

    vectorTableBody.innerHTML = entries
        .map(([id, item]) => {
            const vec = Array.isArray(item) ? item : item.vector || [];
            const preview = vec.length > 4
                ? `[${vec.slice(0, 4).map(n => Number(n).toFixed(2)).join(", ")}, … (${vec.length}D)]`
                : `[${vec.map(n => Number(n).toFixed(2)).join(", ")}]`;

            const metaEntries = Object.entries(item.metadata || {});
            const metaHtml = metaEntries.length > 0
                ? metaEntries.map(([k, v]) => `<span class="meta-pill">${k}: <strong>${v}</strong></span>`).join("")
                : `<span style="color: var(--text-muted); font-size: 12px;">—</span>`;

            return `
            <tr>
                <td class="cell-id">${id}</td>
                <td class="cell-vec">${preview}</td>
                <td><div class="cell-meta">${metaHtml}</div></td>
                <td>
                    <button class="btn-delete-row" onclick="deleteVectorRow('${id}')">Delete</button>
                </td>
            </tr>`;
        })
        .join("");
}

window.deleteVectorRow = async function (vectorId) {
    try {
        const res = await fetch(`${API_BASE}/delete/${encodeURIComponent(vectorId)}`, {
            method: "DELETE"
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Delete failed");

        showOperationResult(data.message || `Deleted ${vectorId}`);
        await syncDatabaseState();
    } catch (err) {
        showOperationResult(`Error: ${err.message}`, null, true);
    }
};

function resetSearchUI() {
    queryInput.value = "";
    resultsContainer.innerHTML = `<p class="empty-message">Your search results will appear here.</p>`;
}

const PAGE_LIMIT = 20;
let currentOffset = 0;
let totalVectors = 0;

const prevPageBtn = document.getElementById("prev-page");
const nextPageBtn = document.getElementById("next-page");
const pageIndicator = document.getElementById("page-indicator");

prevPageBtn.addEventListener("click", async () => {
    if (currentOffset >= PAGE_LIMIT) {
        currentOffset -= PAGE_LIMIT;
        await syncDatabaseState();
    }
});

nextPageBtn.addEventListener("click", async () => {
    if (currentOffset + PAGE_LIMIT < totalVectors) {
        currentOffset += PAGE_LIMIT;
        await syncDatabaseState();
    }
});

function updatePaginationControls(count, shownCount) {
    totalVectors = count;
    if (count === 0) {
        pageIndicator.textContent = "Showing 0–0 of 0";
        prevPageBtn.disabled = true;
        nextPageBtn.disabled = true;
        return;
    }

    const start = currentOffset + 1;
    const end = currentOffset + shownCount;
    pageIndicator.textContent = `Showing ${start.toLocaleString()}–${end.toLocaleString()} of ${count.toLocaleString()}`;
    prevPageBtn.disabled = currentOffset === 0;
    nextPageBtn.disabled = currentOffset + PAGE_LIMIT >= count;
}


async function syncDatabaseState() {
    try {
        const res = await fetch(`${API_BASE}/vectors?offset=${currentOffset}&limit=${PAGE_LIMIT}`);
        if (!res.ok) throw new Error("Offline");
        const data = await res.json();

        statusDot.classList.add("online");
        statusText.textContent = "Database Online";

        const count = data.count || 0;
        const indexExists = Boolean(data.index_exists);

        // If deletions pushed currentOffset past the end, snap back one page
        if (count > 0 && currentOffset >= count) {
            currentOffset = Math.max(0, Math.floor((count - 1) / PAGE_LIMIT) * PAGE_LIMIT);
            return syncDatabaseState();
        }

        vectorCountEl.textContent = count.toLocaleString();
        const pageEntries = Object.keys(data.vectors || {}).length;
        renderVectorTable(data.vectors);
        updatePaginationControls(count, pageEntries);

        dbStatusEl.textContent = count > 0 ? "Active" : "Empty";
        buildIndexBtn.disabled = count === 0;

        if (indexExists) {
            indexStatusEl.textContent = `IVF index loaded from disk (${count.toLocaleString()} vectors available).`;
        } else if (count > 0) {
            indexStatusEl.textContent = `Ready to build IVF index with ${count.toLocaleString()} stored vectors.`;
        } else {
            indexStatusEl.textContent = "Add vectors to your database before building the index.";
        }

        setSearchUnlocked(indexExists);
        if (!indexExists) {
            resetSearchUI();
        }

        return data.vectors || {};
    } catch (err) {
        statusDot.classList.remove("online");
        statusText.textContent = "Database Offline";
        renderVectorTable({});
        updatePaginationControls(0, 0);
        setSearchUnlocked(false);
        return {};
    }
}


// 2. Stage 1: Execute Database Operation

function showOperationResult(title, payload = null, isError = false) {
    operationOutput.hidden = false;
    operationOutput.className = `operation-output ${isError ? "error" : "success"}`;

    if (payload) {
        const formatted = typeof payload === "object" ? JSON.stringify(payload, null, 2) : payload;
        operationOutput.innerHTML = `
            <strong>${title}</strong>
            <pre>${formatted}</pre>
        `;
    } else {
        operationOutput.innerHTML = `<strong>${title}</strong>`;
    }
}

executeBtn.addEventListener("click", async () => {
    const op = operationSelect.value;
    const raw = vectorDataInput.value.trim();

    try {
        let res;
        if (op === "add") {
            res = await fetch(`${API_BASE}/add_vector`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: raw
            });
        } else if (op === "add_multiple") {
            res = await fetch(`${API_BASE}/add_vectors`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: raw
            });
        } else if (op === "search") {
            if (!raw) throw new Error("Please enter a vector ID to search.");
            res = await fetch(`${API_BASE}/search/${encodeURIComponent(raw)}`);
        } else if (op === "delete") {
            if (!raw) throw new Error("Please enter a vector ID to delete.");
            res = await fetch(`${API_BASE}/delete/${encodeURIComponent(raw)}`, {
                method: "DELETE"
            });
        } else if (op === "empty") {
            res = await fetch(`${API_BASE}/delete/all`, {
                method: "DELETE"
            });
        }else if (op === "seed") {
        const count = parseInt(seedCountInput.value, 10);
        const dimensions = parseInt(seedDimInput.value, 10);
        if (!count || count <= 0) throw new Error("Enter a valid number of vectors.");
        if (!dimensions || dimensions <= 0) throw new Error("Enter a valid dimension count.");

        showOperationResult(`Generating ${count.toLocaleString()} (${dimensions}D) vectors...`);

        res = await fetch(`${API_BASE}/seed`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ count, dimensions })
        });
    }

        const text = await res.text();
        let data;
        try {
            data = JSON.parse(text);
        } catch {
            throw new Error(text || `HTTP ${res.status}`);
        }
        if (!res.ok) throw new Error(data.detail || "Request failed");

        if (op === "search") {
            showOperationResult(`Found vector "${raw}":`, data);
        } 
        else if (op === "seed") {
            const queriesText = (data.sample_queries || [])
                .map((q, i) => `Query ${i + 1}:\n${JSON.stringify(q)}`)
                .join("\n\n");
            showOperationResult(`${data.message} Copy a sample query below for Stage 3:`, queriesText);
        }else {
            const msg = typeof data === "string" ? data : data.message || "Operation completed";
            showOperationResult(msg);
            vectorDataInput.value = "";
        }

        await syncDatabaseState();
    } catch (err) {
        showOperationResult(`Error: ${err.message}`, null, true);
    }
});


// 3. Stage 2: Build IVF Index
buildIndexBtn.addEventListener("click", async () => {
    try {
        indexStatusEl.textContent = "Building IVF index...";
        const storedVectors = await syncDatabaseState();

        // Convert { id: { vector: [...] } } or { id: [...] } into { id: [floats] }
        const vectorDict = {};
        for (const [id, val] of Object.entries(storedVectors)) {
            vectorDict[id] = Array.isArray(val) ? val : val.vector;
        }

        const payload = {
            vector_dict: {},
            nlist: parseInt(nlistInput.value, 10) || 2,
            tolerance: parseFloat(toleranceInput.value) || 0.0001,
            max_iter: parseInt(maxIterInput.value, 10) || 100
        };

        const res = await fetch(`${API_BASE}/ivf/build`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Build failed");

        indexStatusEl.textContent = `Index built (${data.vectors_processed} vectors indexed).`;

        // Unlock Stage 3
        searchSection.classList.remove("disabled-panel");
        [queryInput, strategySelect, topKInput, nprobeInput, searchBtn, clearQueryBtn].forEach(
            el => (el.disabled = false)
        );
    } catch (err) {
        indexStatusEl.textContent = `Build failed: ${err.message}`;
    }
});

// 4. Stage 3: Search Vectors
searchBtn.addEventListener("click", async () => {
    try {
        const rawQuery = queryInput.value.trim();
        if (!rawQuery) {
            throw new Error("Please enter a query vector (e.g. [0.94, 0.87, 0.12, 0.05]).");
        }

        let queryArray;
        try {
            queryArray = JSON.parse(rawQuery);
        } catch {
            throw new Error("Invalid vector format. Use a JSON array of numbers like [0.1, 0.2, 0.3].");
        }

        const payload = {
            query: queryArray,
            strategy: strategySelect.value,
            top_k: parseInt(topKInput.value, 10) || 5,
            nprobe: parseInt(nprobeInput.value, 10) || 1
        };

        resultsContainer.innerHTML = `<p class="empty-message">Searching index...</p>`;

        const res = await fetch(`${API_BASE}/ivf/search`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        const text = await res.text();
        let data;
        try {
            data = JSON.parse(text);
        } catch {
            throw new Error(text || `HTTP ${res.status}`);
        }
        if (!res.ok) throw new Error(data.detail || "Search failed");

        renderResults(data.results);
    } catch (err) {
        resultsContainer.innerHTML = `
            <p class="empty-message search-error">Error: ${err.message}</p>
        `;
    }
});


function renderResults(results) {
    const entries = Object.entries(results || {});
    if (entries.length === 0) {
        resultsContainer.innerHTML = `<p class="empty-message">No matching vectors found.</p>`;
        return;
    }

    resultsContainer.innerHTML = entries
        .map(([id, info], idx) => {
            const metaEntries = Object.entries(info.metadata || {});
            const metaHtml = metaEntries.length > 0
                ? `<div class="result-meta">
                    ${metaEntries
                        .map(([k, v]) => `<span class="meta-pill">${k}: <strong>${v}</strong></span>`)
                        .join("")}
                   </div>`
                : "";

            return `
            <div class="result-card">
                <div class="result-main">
                    <div class="result-info">
                        <span class="result-rank">#${idx + 1}</span>
                        <span class="result-id">${id}</span>
                    </div>
                    ${metaHtml}
                </div>
                <span class="result-score">Score: ${info.score.toFixed(4)}</span>
            </div>`;
        })
        .join("");
}


clearQueryBtn.addEventListener("click", resetSearchUI);


// Initial check when page loads
syncDatabaseState();
