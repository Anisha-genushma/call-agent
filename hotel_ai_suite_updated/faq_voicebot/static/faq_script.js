// ──────────────────────────────────────────────
// Grand Palace Hotel Voicebot — Frontend Script
// Talks to FastAPI /chat (RAG + Claude backend)
// ──────────────────────────────────────────────

// DOM Elements
const micBtn        = document.getElementById('micBtn');
const micIcon       = document.getElementById('micIcon');
const statusBadge   = document.getElementById('statusBadge');
const statusText    = document.getElementById('statusText');
const waveform      = document.getElementById('waveform');
const chatLog       = document.getElementById('chatLog');
const keyboardBtn   = document.getElementById('keyboardBtn');
const stopSpeakBtn  = document.getElementById('stopSpeakBtn');
const textInputForm = document.getElementById('textInputForm');
const manualInput   = document.getElementById('manualInput');

// ── Conversation history ──
// Persisted in this browser via localStorage so old chat reappears
// after a page reload (similar to ChatGPT). Sent with every /chat
// request so the bot can resolve follow-ups like "what about its price?"
// Unbounded — the whole conversation is kept, both in storage and in
// the scrollable chat log below.
const HISTORY_STORAGE_KEY = 'grandPalaceChatHistory';

function loadHistory() {
    try {
        const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed : [];
    } catch (err) {
        console.error('Failed to load chat history from storage:', err);
        return [];
    }
}

function saveHistory() {
    try {
        localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(conversationHistory));
    } catch (err) {
        console.error('Failed to save chat history to storage:', err);
    }
}

let conversationHistory = loadHistory();

// ── Append a message bubble to the scrollable chat log ──
function appendMessage(role, text) {
    const bubble = document.createElement('div');
    bubble.className = `speech-bubble ${role === 'user' ? 'user-bubble' : 'assistant-bubble'}`;
    bubble.dataset.role = role;

    const label = document.createElement('span');
    label.className = 'bubble-label';
    label.textContent = role === 'user' ? 'You' : 'Assistant';

    const body = document.createElement('p');
    body.className = 'bubble-text';
    body.textContent = text;

    bubble.appendChild(label);
    bubble.appendChild(body);
    chatLog.appendChild(bubble);

    // Auto-scroll to the latest message.
    chatLog.scrollTop = chatLog.scrollHeight;

    return bubble;
}

// ── Render any previously-saved history into the chat log on load ──
function renderSavedHistory() {
    if (!conversationHistory.length) return;

    // The static greeting bubble already in the HTML is only shown
    // when there's no prior history; once a real conversation exists,
    // replace it with the saved thread instead of stacking on top.
    chatLog.innerHTML = '';
    for (const turn of conversationHistory) {
        appendMessage(turn.role, turn.text);
    }
}
renderSavedHistory();

// ── Speech Recognition ──
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition  = null;
let isListening  = false;

if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous     = false;
    recognition.lang           = 'en-US';
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
        isListening = true;
        updateStatus('Listening...', 'listening');
        micBtn.classList.add('listening');
        waveform.classList.add('active');
        stopSpeech();
    };

    recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        handleUserQuery(transcript);
    };

    recognition.onerror = (event) => {
        console.error('Speech Recognition Error:', event.error);
        if (event.error === 'not-allowed') {
            updateStatus('Microphone blocked', 'processing');
            appendMessage('assistant', 'Microphone access is blocked. Please enable it in browser settings.');
        } else {
            updateStatus('Error listening', '');
            appendMessage('assistant', "Sorry, I couldn't hear you. Please click the mic and try again.");
        }
        resetMicUI();
    };

    recognition.onend = () => { resetMicUI(); };
} else {
    statusText.textContent = 'Voice Input Unavailable';
    statusBadge.querySelector('.status-dot').style.backgroundColor = '#ef4444';
    statusBadge.querySelector('.status-dot').style.boxShadow = 'none';
}

// ── UI Helpers ──
function resetMicUI() {
    isListening = false;
    micBtn.classList.remove('listening');
    waveform.classList.remove('active');
    if (statusText.textContent === 'Listening...') updateStatus('Ready', '');
}

function updateStatus(text, className) {
    statusText.textContent = text;
    statusBadge.className = 'status-badge';
    if (className) statusBadge.classList.add(className);
}

// ── Core Query Handler ──
async function handleUserQuery(query) {
    if (!query || !query.trim()) return;
    const trimmedQuery = query.trim();

    // Append the user's message to the scrollable chat log.
    appendMessage('user', trimmedQuery);
    updateStatus('Thinking...', 'processing');

    // Show a temporary "thinking" bubble for the assistant, which we
    // update in place once the real answer arrives (so we don't end up
    // with a stray "…" bubble left behind in the scrollable history).
    const thinkingBubble = appendMessage('assistant', '…');

    try {
        // POST to FastAPI /chat (RAG + Gemini pipeline), including the
        // full conversation so far so the bot can resolve follow-ups.
        const res = await fetch('/faq/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: trimmedQuery,
                history: conversationHistory
            })
        });

        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: 'Unknown error' }));
            throw new Error(err.detail || `HTTP ${res.status}`);
        }

        const data = await res.json();
        const answer = data.answer || "I'm sorry, I didn't get a response. Please try again.";

        thinkingBubble.querySelector('.bubble-text').textContent = answer;
        updateStatus('Ready', '');
        speakText(answer);

        // Record this exchange in history for future turns, and persist
        // it so the conversation reappears after a page reload.
        conversationHistory.push({ role: 'user', text: trimmedQuery });
        conversationHistory.push({ role: 'assistant', text: answer });
        saveHistory();

    } catch (err) {
        console.error('Chat error:', err);
        const fallback = 'Sorry, I encountered an error. Please try again or contact our front desk.';
        thinkingBubble.querySelector('.bubble-text').textContent = fallback;
        updateStatus('Error', 'processing');
        speakText(fallback);
        setTimeout(() => updateStatus('Ready', ''), 3000);
        // Note: a failed turn is NOT added to history, so a bad request
        // doesn't poison future context with an error message.
    }
}

// ── Text-to-Speech ──
function speakText(text) {
    if (!('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);

    utterance.onstart = () => {
        updateStatus('Speaking...', 'speaking');
        waveform.classList.add('speaking-active');
    };
    utterance.onend = () => {
        updateStatus('Ready', '');
        waveform.classList.remove('speaking-active');
    };
    utterance.onerror = () => {
        updateStatus('Ready', '');
        waveform.classList.remove('speaking-active');
    };

    // Prefer a natural English Google voice
    const voices = window.speechSynthesis.getVoices();
    const voice = voices.find(v => v.lang.startsWith('en') && v.name.includes('Google'))
                || voices.find(v => v.lang.startsWith('en'))
                || voices[0];
    if (voice) utterance.voice = voice;

    utterance.rate   = 0.95;
    utterance.pitch  = 1.0;
    utterance.volume = 1.0;

    window.speechSynthesis.speak(utterance);
}

function stopSpeech() {
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        updateStatus('Ready', '');
        waveform.classList.remove('speaking-active');
    }
}

// ── Event Listeners ──
if (recognition) {
    micBtn.addEventListener('click', () => {
        if (isListening) {
            recognition.stop();
        } else {
            stopSpeech();
            recognition.start();
        }
    });
} else {
    micBtn.addEventListener('click', () => {
        alert('Speech Recognition is not supported by your browser. Please type your query instead.');
        toggleKeyboardForm(true);
    });
}

stopSpeakBtn.addEventListener('click', stopSpeech);

keyboardBtn.addEventListener('click', () => {
    const isHidden = textInputForm.style.display === 'none';
    toggleKeyboardForm(isHidden);
});

function toggleKeyboardForm(show) {
    if (show) {
        textInputForm.style.display = 'flex';
        manualInput.focus();
        keyboardBtn.innerHTML = '<i class="fa-solid fa-microphone-slash"></i> Speech Mode';
    } else {
        textInputForm.style.display = 'none';
        keyboardBtn.innerHTML = '<i class="fa-solid fa-keyboard"></i> Type a Question';
    }
}

textInputForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const val = manualInput.value.trim();
    if (val) {
        stopSpeech();
        handleUserQuery(val);
        manualInput.value = '';
    }
});

// Preset FAQ click helper
function askPreset(questionText) {
    stopSpeech();
    handleUserQuery(questionText);
}

// Preload voices in Chrome (loaded asynchronously)
if ('speechSynthesis' in window) {
    window.speechSynthesis.getVoices();
    if (window.speechSynthesis.onvoiceschanged !== undefined) {
        window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
    }
}