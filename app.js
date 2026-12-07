const API_URL = "https://api.openai.com/v1/chat/completions";
const WEBLLM_CDN = "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm";

const DEFAULT_PROVIDER = "local";
const DEFAULT_LOCAL_MODEL = "Qwen3.5-2B-q4f16_1-MLC";
const DEFAULT_MAX_TOKENS = 200;
const DEFAULT_API_TIMEOUT = 20000;

const LOCAL_MODELS = [
    { id: "gemma3-1b-it-q4f16_1-MLC", label: "Gemma 3 1B Instruct (~0.7 GB, fastest)", thinking: false },
    { id: "LFM2.5-1.2B-Instruct-q4f16_1-MLC", label: "LFM 2.5 1.2B Instruct (~1.0 GB, fast)", thinking: false },
    { id: "Qwen3.5-2B-q4f16_1-MLC", label: "Qwen 3.5 2B (~2.2 GB, default)", thinking: true },
    { id: "Ministral-3-3B-Instruct-2512-BF16-q4f16_1-MLC", label: "Ministral 3 3B Instruct (~2.9 GB, prose)", thinking: false },
    { id: "gemma-4-E2B-it-q4f16_1-MLC", label: "Gemma 4 E2B Instruct (~3.4 GB)", thinking: false },
    { id: "Qwen3.5-4B-q4f16_1-MLC", label: "Qwen 3.5 4B (~3.9 GB, high quality)", thinking: true },
    { id: "Qwen3.5-9B-q4f16_1-MLC", label: "Qwen 3.5 9B (~6.4 GB, best quality)", thinking: true },
];

function findLocalModel(id) {
    return LOCAL_MODELS.find((m) => m.id === id) || null;
}

var AI_PROVIDER = localStorage.getItem("AI_PROVIDER") || DEFAULT_PROVIDER;
var LOCAL_MODEL = localStorage.getItem("LOCAL_MODEL") || DEFAULT_LOCAL_MODEL;
var API_KEY = localStorage.getItem("API_KEY");
var MAX_TOKENS = localStorage.getItem("MAX_TOKENS");
var API_TIMEOUT = localStorage.getItem("API_TIMEOUT");
var SHOW_HELP_ON_START = localStorage.getItem("SHOW_HELP_ON_START");

let localEngine = null;
let loadedModelId = null;
let localWorker = null;
let engineLoadPromise = null;

function isEmptyStored(val) {
    return val === null || val === undefined || val === "" || val === "null" || val === "undefined";
}

function set_api_settings() {
    if (isEmptyStored(AI_PROVIDER)) {
        AI_PROVIDER = DEFAULT_PROVIDER;
        localStorage.setItem("AI_PROVIDER", AI_PROVIDER);
    }

    if (isEmptyStored(LOCAL_MODEL) || !findLocalModel(LOCAL_MODEL)) {
        LOCAL_MODEL = DEFAULT_LOCAL_MODEL;
        localStorage.setItem("LOCAL_MODEL", LOCAL_MODEL);
    }

    if (isEmptyStored(MAX_TOKENS) || isNaN(parseInt(MAX_TOKENS, 10))) {
        MAX_TOKENS = DEFAULT_MAX_TOKENS;
        localStorage.setItem("MAX_TOKENS", MAX_TOKENS);
    }

    if (isEmptyStored(API_TIMEOUT) || isNaN(parseInt(API_TIMEOUT, 10))) {
        API_TIMEOUT = DEFAULT_API_TIMEOUT;
        localStorage.setItem("API_TIMEOUT", API_TIMEOUT);
    }
}

function get_api_settings() {
    AI_PROVIDER = localStorage.getItem("AI_PROVIDER") || DEFAULT_PROVIDER;
    const storedModel = localStorage.getItem("LOCAL_MODEL");
    LOCAL_MODEL = findLocalModel(storedModel) ? storedModel : DEFAULT_LOCAL_MODEL;
    API_KEY = localStorage.getItem("API_KEY");
    if (isEmptyStored(API_KEY)) {
        API_KEY = "";
    }
    const parsedTokens = parseInt(localStorage.getItem("MAX_TOKENS"), 10);
    MAX_TOKENS = isNaN(parsedTokens) || parsedTokens <= 0 ? DEFAULT_MAX_TOKENS : parsedTokens;
    const parsedTimeout = parseInt(localStorage.getItem("API_TIMEOUT"), 10);
    API_TIMEOUT = isNaN(parsedTimeout) || parsedTimeout <= 0 ? DEFAULT_API_TIMEOUT : parsedTimeout;
    SHOW_HELP_ON_START = localStorage.getItem("SHOW_HELP_ON_START");
    return {
        AI_PROVIDER: AI_PROVIDER,
        LOCAL_MODEL: LOCAL_MODEL,
        API_KEY: API_KEY,
        MAX_TOKENS: MAX_TOKENS,
        API_TIMEOUT: API_TIMEOUT,
    };
}

function notifyModelStatus(text, progress) {
    if (typeof window.onModelStatus === "function") {
        window.onModelStatus({ text: text, progress: progress });
    }
}

function getInstruction(kind, maxTokens) {
    switch (kind) {
        case "autocomplete":
            return `You are a writing assistant. You need to complete the following text and only return the part you add. Follow the rules below.
- Keep any markdown formatting syntax in the text.
- Do not change the meaning of the text.
- Do not plagiarize the text.
- Be fluent and natural sounding.
- Be brief and concise.
- Do not go over one paragraph with ${maxTokens} words.
- Only return the part you add`;
        case "fluent":
            return `You are an AI writing assistant. You are expected to improve the writing of the given text and follow these rules.
- Keep the markdown formatting of the input text in the output text.
- Do not change the meaning of the text.
- Do not plagiarize the text.
- Keep the paraphrase as the same length as the input text as much as possible.
- Be fluent and natural sounding.
- Be brief and concise.`;
        case "paraphrase":
            return `You are an AI writing assistant. You are expected to paraphrase the given text and follow these rules.
- Keep the markdown formatting of the input text in the output text.
- Do not change the meaning of the text.
- Do not plagiarize the text.
- Keep the paraphrase as the same length as the input text as much as possible.
- Be fluent and natural sounding.`;
        case "spelling":
            return `You are an AI writing assistant. You are expected to correct the spelling of the given text and follow these rules.
- Keep the markdown formatting of the input text in the output text.
- Do not change the meaning of the text.
- Do not plagiarize the text.
- Keep the paraphrase as the same length as the input text as much as possible.
- Be fluent and natural sounding.`;
        case "custom":
            return `You are an AI writing assistant, and you are instructed to follow the user's instructions provided in the text, which are separated by a new line and a dash (--). Additionally, you must adhere to the following rules:
- Retain any markdown formatting syntax in the text.
- Preserve the original meaning of the text.
- Avoid plagiarism by generating original content.
- Maintain a fluent and natural-sounding writing style.
- Be brief and concise, not exceeding one paragraph or ${maxTokens} words.
- Only provide the portion of text that you add or modify.`;
        case "custom_with_input":
            return `You are an AI writing assistant. You follow the instruction and use the input text to perform the task. The instruction and the prompt are separated by a new line and dash (--). Also follow the rules below.
- Keep any markdown formatting syntax in the text.
- Do not change the meaning of the text.
- Do not plagiarize the text.
- Be fluent and natural sounding.
- Be brief and concise.
- Do not go over one paragraph with ${maxTokens} words.
- Only return the part you add`;
        default:
            return "";
    }
}

async function resetLocalEngine() {
    if (localEngine && typeof localEngine.unload === "function") {
        try {
            await localEngine.unload();
        } catch (err) {
            console.warn("Error unloading local engine:", err);
        }
    }
    if (localWorker) {
        localWorker.terminate();
        localWorker = null;
    }
    localEngine = null;
    loadedModelId = null;
    engineLoadPromise = null;
}

async function ensureLocalEngine(modelId) {
    if (!("gpu" in navigator)) {
        throw new Error(
            "WebGPU is not available in this browser. Use a WebGPU-enabled browser (Chrome, Edge, Safari, or Firefox) or switch AI Engine to OpenAI API in Settings."
        );
    }

    if (localEngine && loadedModelId === modelId) {
        return localEngine;
    }

    if (engineLoadPromise) {
        return engineLoadPromise;
    }

    engineLoadPromise = (async () => {
        try {
            if (localEngine && loadedModelId !== modelId) {
                notifyModelStatus(`Switching model to ${modelId}...`, 0);
                await localEngine.reload(modelId);
                loadedModelId = modelId;
                notifyModelStatus(`Model ready: ${modelId}`, 1);
                return localEngine;
            }

            notifyModelStatus(`Loading WebLLM runtime...`, 0);
            const webllm = await import(WEBLLM_CDN);

            localWorker = new Worker("./meai-worker.js", { type: "module" });
            localEngine = await webllm.CreateWebWorkerMLCEngine(localWorker, modelId, {
                initProgressCallback: (report) => {
                    const pct = typeof report.progress === "number" ? report.progress : null;
                    notifyModelStatus(report.text || `Loading ${modelId}...`, pct);
                },
            });
            loadedModelId = modelId;
            notifyModelStatus(`Model ready: ${modelId}`, 1);
            return localEngine;
        } catch (err) {
            await resetLocalEngine();
            throw err;
        } finally {
            engineLoadPromise = null;
        }
    })();

    return engineLoadPromise;
}

async function preloadLocalModel() {
    const settings = get_api_settings();
    return ensureLocalEngine(settings.LOCAL_MODEL);
}

function stripThinkingTags(text) {
    return String(text || "").replace(/<think>[\s\S]*?<\/think>\s*/g, "").trim();
}

async function run_local(instruction, input, settings) {
    const engine = await ensureLocalEngine(settings.LOCAL_MODEL);
    notifyModelStatus(`Generating with ${settings.LOCAL_MODEL}...`, null);
    const modelMeta = findLocalModel(settings.LOCAL_MODEL);
    const request = {
        messages: [
            { role: "system", content: instruction },
            { role: "user", content: input },
        ],
        max_tokens: settings.MAX_TOKENS,
        temperature: 0.7,
    };
    if (modelMeta && modelMeta.thinking) {
        request.extra_body = { enable_thinking: false };
    }
    const reply = await engine.chat.completions.create(request);
    if (!reply || !reply.choices || !reply.choices.length || !reply.choices[0].message) {
        throw new Error("Local model returned an empty response.");
    }
    return stripThinkingTags(reply.choices[0].message.content);
}

async function run_openai_api(instruction, input, settings) {
    let apiKey = settings.API_KEY;
    if (isEmptyStored(apiKey)) {
        apiKey = prompt("Enter your OpenAI API key to use OpenAI mode.");
        if (isEmptyStored(apiKey)) {
            throw new Error("OpenAI API key is required in OpenAI mode.");
        }
        localStorage.setItem("API_KEY", apiKey);
        API_KEY = apiKey;
    }

    notifyModelStatus("Calling OpenAI API...", null);
    const controller = new AbortController();
    const timeout = setTimeout(() => {
        controller.abort();
    }, settings.API_TIMEOUT);

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                Authorization: `Bearer ${apiKey}`,
            },
            body: JSON.stringify({
                model: "gpt-4",
                messages: [
                    { role: "system", content: instruction },
                    { role: "user", content: input },
                ],
                max_tokens: settings.MAX_TOKENS,
            }),
            signal: controller.signal,
        });
        clearTimeout(timeout);

        const data = await response.json();
        if (!response.ok) {
            const msg = (data && data.error && data.error.message) || `HTTP ${response.status}`;
            throw new Error(`OpenAI API error: ${msg}`);
        }
        if (!data || !data.choices || !data.choices.length || !data.choices[0].message) {
            throw new Error("OpenAI API returned an empty response.");
        }
        return data.choices[0].message.content;
    } catch (error) {
        clearTimeout(timeout);
        throw error;
    }
}

async function run_ai(instruction, input) {
    try {
        set_api_settings();
        const settings = get_api_settings();
        if (settings.AI_PROVIDER === "openai") {
            return await run_openai_api(instruction, input, settings);
        }
        return await run_local(instruction, input, settings);
    } catch (error) {
        console.error("ME_AI error:", error);
        const message = error && error.message ? error.message : String(error);
        notifyModelStatus(`Error: ${message}`, null);
        alert(`ME_AI Error: ${message}`);
        return null;
    }
}

async function auto_complete(input) {
    const settings = get_api_settings();
    return await run_ai(getInstruction("autocomplete", settings.MAX_TOKENS), input);
}

async function make_fluent(input) {
    const settings = get_api_settings();
    return await run_ai(getInstruction("fluent", settings.MAX_TOKENS), input);
}

async function paraphrase(input) {
    const settings = get_api_settings();
    return await run_ai(getInstruction("paraphrase", settings.MAX_TOKENS), input);
}

async function correctSpelling(input) {
    const settings = get_api_settings();
    return await run_ai(getInstruction("spelling", settings.MAX_TOKENS), input);
}

async function userInstruction(instruction, input) {
    const settings = get_api_settings();
    if (input === "" || input === null || input === undefined) {
        return await run_ai(getInstruction("custom", settings.MAX_TOKENS), "\n--\n" + instruction);
    }
    return await run_ai(
        getInstruction("custom_with_input", settings.MAX_TOKENS),
        "\n--\n" + instruction + "\n--\n" + input
    );
}

document.addEventListener("DOMContentLoaded", function () {
    set_api_settings();
    get_api_settings();
});
