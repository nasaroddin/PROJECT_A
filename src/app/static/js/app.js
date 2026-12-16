/* ==========================================================================
   ALFRED NEURAL INTERFACE v2.0 — BATCAVE EDITION
   Main Application Logic
   ========================================================================== */

// --- Global State ---
const State = {
  sessionId: null,
  messageCount: 0,
  factCount: 0,
  sessionStart: Date.now(),
  isProcessing: false,
  latency: 0,
  threatLevel: 5,
  plans: [], // Active plans from API
  activePlanId: null,
  directives: [
    { id: 0, name: 'Independent Reasoning', active: true },
    { id: 1, name: 'Self-Criticism', active: true },
    { id: 2, name: 'Critical Thinking', active: true },
    { id: 3, name: 'Autonomous Planning', active: true },
    { id: 4, name: 'Long-Term Memory', active: true },
    { id: 5, name: 'Research & Discovery', active: true },
    { id: 6, name: 'Threat Assessment', active: false },
    { id: 7, name: 'Protocol Enforcement', active: false },
  ],
  density: 'standard', // 'standard' | 'compact'
  voiceEnabled: false,
  ws: null,
  wsConnected: false,
  wsReconnectAttempts: 0,
  maxReconnectAttempts: 5,
  streamingMessageId: null,
  streamingText: '',
};

// --- DOM References ---
const DOM = {};

// --- Utility Functions ---
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

function formatTime(ms) {
  const s = Math.floor(ms / 1000);
  const m = Math.floor(s / 60);
  const h = Math.floor(m / 60);
  return `${String(h).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

function formatDuration(ms) {
  const hours = ms / 3600000;
  return hours.toFixed(1);
}

function debounce(fn, delay) {
  let timeoutId;
  return (...args) => {
    clearTimeout(timeoutId);
    timeoutId = setTimeout(() => fn(...args), delay);
  };
}

function throttle(fn, limit) {
  let inThrottle;
  return (...args) => {
    if (!inThrottle) {
      fn(...args);
      inThrottle = true;
      setTimeout(() => (inThrottle = false), limit);
    }
  };
}

// --- WebSocket Connection Management ---
function connectWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${protocol}//${window.location.host}/ws/chat`;

  try {
    State.ws = new WebSocket(wsUrl);

    State.ws.onopen = () => {
      console.log('[WS] Neural link established');
      State.wsConnected = true;
      State.wsReconnectAttempts = 0;
      updateConnectionStatus('connected');
      showToast('NEURAL LINK', 'Secure WebSocket connection established', 'success');
    };

    State.ws.onmessage = (event) => {
      handleWebSocketMessage(JSON.parse(event.data));
    };

    State.ws.onclose = () => {
      console.log('[WS] Connection closed');
      State.wsConnected = false;
      updateConnectionStatus('disconnected');
      attemptReconnect();
    };

    State.ws.onerror = (error) => {
      console.error('[WS] Error:', error);
      updateConnectionStatus('error');
    };
  } catch (e) {
    console.error('[WS] Failed to create connection:', e);
    attemptReconnect();
  }
}

function attemptReconnect() {
  if (State.wsReconnectAttempts >= State.maxReconnectAttempts) {
    showToast('CONNECTION LOST', 'Unable to re-establish neural link', 'error');
    updateConnectionStatus('failed');
    return;
  }

  State.wsReconnectAttempts++;
  const delay = Math.min(1000 * Math.pow(2, State.wsReconnectAttempts), 30000);
  showToast('RECONNECTING', `Attempt ${State.wsReconnectAttempts}/${State.maxReconnectAttempts} in ${delay/1000}s...`, 'warning');

  setTimeout(() => {
    if (!State.wsConnected) {
      connectWebSocket();
    }
  }, delay);
}

function updateConnectionStatus(status) {
  const dot = DOM.chatDot;
  const stateEl = DOM.chatState;

  // Reset classes
  dot.className = 'chat-dot';
  switch (status) {
    case 'connected':
      stateEl.textContent = 'NEURAL LINK ACTIVE';
      break;
    case 'connecting':
      dot.classList.add('connecting');
      stateEl.textContent = 'ESTABLISHING LINK...';
      break;
    case 'disconnected':
      dot.classList.add('disconnected');
      stateEl.textContent = 'LINK SEVERED';
      break;
    case 'error':
      dot.classList.add('error');
      stateEl.textContent = 'TRANSMISSION ERROR';
      break;
    case 'failed':
      dot.classList.add('failed');
      stateEl.textContent = 'LINK FAILED';
      break;
  }
}

function sendWebSocketMessage(message) {
  if (State.ws && State.ws.readyState === WebSocket.OPEN) {
    State.ws.send(JSON.stringify(message));
    return true;
  }
  return false;
}

function handleWebSocketMessage(message) {
  switch (message.type) {
    case 'connected':
      // Connection established
      showToast('SYSTEM', message.message, 'info');
      break;

    case 'token':
      // Streaming token received
      handleStreamingToken(message.text);
      break;

    case 'complete':
      // Streaming complete
      handleStreamingComplete(message.full_response);
      break;

    case 'typing':
      // Typing indicator from server
      if (message.status) {
        showServerTypingIndicator();
      } else {
        hideServerTypingIndicator();
      }
      break;

    case 'error':
      // Error from server
      handleStreamingError(message.message);
      break;

    case 'pong':
      // Latency measurement
      const latency = Math.round((Date.now() - message.timestamp) / 2);
      State.latency = latency;
      DOM.latencyValue.textContent = latency;
      break;

    case 'vitals':
      // Real-time vitals update
      updateVitalsFromServer(message.data);
      break;
  }
}

let serverTypingId = null;

function showServerTypingIndicator() {
  const scroll = DOM.chatScroll;
  serverTypingId = 'server-typing-' + Date.now();
  const typing = document.createElement('div');
  typing.className = 'message assistant typing-indicator server-typing';
  typing.id = serverTypingId;
  typing.innerHTML = `
    <div class="message-avatar">ALFRED</div>
    <div class="message-content">
      <div class="typing-indicator">
        <span class="typing-dots"><span></span><span></span><span></span></span>
        <span>PROCESSING NEURAL PATHWAYS</span>
      </div>
    </div>
  `;
  scroll.appendChild(typing);
  scroll.scrollTop = scroll.scrollHeight;
}

function hideServerTypingIndicator() {
  if (serverTypingId) {
    const el = document.getElementById(serverTypingId);
    if (el) el.remove();
    serverTypingId = null;
  }
}

function handleStreamingToken(token) {
  // If no streaming message exists yet, create one
  if (!State.streamingMessageId) {
    State.streamingMessageId = 'stream-' + Date.now();
    State.streamingText = '';

    const scroll = DOM.chatScroll;
    const msg = document.createElement('div');
    msg.className = 'message assistant streaming';
    msg.id = State.streamingMessageId;

    const now = new Date();
    const timeStr = now.toLocaleTimeString('en-GB', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });

    msg.innerHTML = `
      <div class="message-avatar">ALFRED</div>
      <div class="message-content">
        <div class="message-header">
          <span class="message-sender">ALFRED PENNYWORTH</span>
          <span class="message-time">${timeStr}</span>
        </div>
        <div class="message-text streaming-text"></div>
      </div>
    `;

    scroll.appendChild(msg);
    scroll.scrollTop = scroll.scrollHeight;
  }

  // Append token
  State.streamingText += token;
  const textEl = document.querySelector(`#${State.streamingMessageId} .streaming-text`);
  if (textEl) {
    textEl.textContent = State.streamingText;
    DOM.chatScroll.scrollTop = DOM.chatScroll.scrollHeight;
  }
}

function handleStreamingComplete(fullResponse) {
  if (State.streamingMessageId) {
    // Convert streaming message to regular message
    const msgEl = document.getElementById(State.streamingMessageId);
    if (msgEl) {
      msgEl.classList.remove('streaming');
      const textEl = msgEl.querySelector('.streaming-text');
      if (textEl) {
        textEl.classList.remove('streaming-text');
        textEl.classList.add('message-text');
      }
    }

    State.streamingMessageId = null;
    State.streamingText = '';

    // Update stats
    State.messageCount += 2;
    DOM.statMessages.textContent = State.messageCount;
    DOM.memoryMsgFill.style.width = `${Math.min(100, State.messageCount * 2)}%`;

    // Update threat level
    updateThreatLevel();
  }
  hideServerTypingIndicator();
  State.isProcessing = false;
  setInputState('ready');
  DOM.chatInput.focus();
}

function handleStreamingError(errorMessage) {
  hideServerTypingIndicator();

  // Remove streaming message if exists
  if (State.streamingMessageId) {
    const msgEl = document.getElementById(State.streamingMessageId);
    if (msgEl) msgEl.remove();
    State.streamingMessageId = null;
    State.streamingText = '';
  }

  appendMessage('assistant', `⚠ Transmission failed: ${errorMessage}`, true);
  showToast('TRANSMISSION ERROR', errorMessage, 'error');
  State.isProcessing = false;
  setInputState('ready');
  DOM.chatInput.focus();
}

function updateVitalsFromServer(data) {
  if (data.cortex !== undefined) {
    DOM.vitalCortex.textContent = data.cortex + '%';
    DOM.fillCortex.style.width = data.cortex + '%';
  }
  if (data.memory !== undefined) {
    DOM.vitalMemory.textContent = data.memory + '%';
    DOM.fillMemory.style.width = data.memory + '%';
  }
  if (data.reasoning !== undefined) {
    DOM.vitalReasoning.textContent = data.reasoning + '%';
    DOM.fillReasoning.style.width = data.reasoning + '%';
  }
  if (data.link !== undefined) {
    DOM.vitalLink.textContent = data.link;
    DOM.fillLink.style.width = '100%';
  }
  if (data.threat !== undefined) {
    State.threatLevel = data.threat;
    DOM.threatFill.style.width = data.threat + '%';
    const labels = [
      [0, 15, 'MINIMAL'],
      [15, 35, 'LOW'],
      [35, 60, 'ELEVATED'],
      [60, 80, 'HIGH'],
      [80, 101, 'CRITICAL'],
    ];
    const level = labels.find(([min, max]) => data.threat >= min && data.threat < max);
    DOM.threatValue.textContent = level ? level[2] : 'MINIMAL';
    DOM.threatValue.style.color = data.threat > 60 ? 'var(--danger-1)' : data.threat > 35 ? 'var(--amber-1)' : 'var(--gold-1)';
  }
}

// --- Toast System ---
function showToast(title, message, type = 'info', duration = 4000) {
  const container = DOM.toastContainer;
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `
    <div class="toast-icon">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="20" height="20">
        ${type === 'success' ? '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>' : ''}
        ${type === 'error' ? '<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>' : ''}
        ${type === 'warning' ? '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>' : ''}
        ${type === 'info' ? '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>' : ''}
      </svg>
    </div>
    <div class="toast-content">
      <div class="toast-title">${title}</div>
      <div class="toast-message">${message}</div>
    </div>
    <button class="toast-close" aria-label="Dismiss">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="16" height="16"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
    </button>
  `;

  toast.querySelector('.toast-close').addEventListener('click', () => removeToast(toast));
  container.appendChild(toast);

  if (duration > 0) {
    setTimeout(() => removeToast(toast), duration);
  }

  return toast;
}

function removeToast(toast) {
  toast.classList.add('removing');
  toast.addEventListener('animationend', () => toast.remove());
}

// --- Particle Atmosphere (Background Canvas) ---
class ParticleAtmosphere {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.particles = [];
    this.mouse = { x: 0, y: 0 };
    this.animationId = null;
    this.resize();
    this.initParticles();
    this.bindEvents();
    this.animate();
  }

  resize() {
    this.canvas.width = window.innerWidth;
    this.canvas.height = window.innerHeight;
  }

  initParticles() {
    const count = Math.min(120, Math.floor((this.canvas.width * this.canvas.height) / 15000));
    this.particles = [];
    for (let i = 0; i < count; i++) {
      this.particles.push({
        x: Math.random() * this.canvas.width,
        y: Math.random() * this.canvas.height,
        vx: (Math.random() - 0.5) * 0.3,
        vy: (Math.random() - 0.5) * 0.3,
        radius: Math.random() * 1.5 + 0.5,
        opacity: Math.random() * 0.5 + 0.1,
        hue: Math.random() > 0.7 ? 45 : (Math.random() > 0.5 ? 190 : 210), // gold, cyan, or neutral
      });
    }
  }

  bindEvents() {
    window.addEventListener('resize', debounce(() => this.resize(), 150));
    document.addEventListener('mousemove', (e) => {
      this.mouse.x = e.clientX;
      this.mouse.y = e.clientY;
    });
  }

  animate() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    // Update and draw particles
    this.particles.forEach((p, i) => {
      // Mouse influence
      const dx = this.mouse.x - p.x;
      const dy = this.mouse.y - p.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      if (dist < 150) {
        const force = (150 - dist) / 150 * 0.02;
        p.vx -= (dx / dist) * force;
        p.vy -= (dy / dist) * force;
      }

      // Velocity decay
      p.vx *= 0.99;
      p.vy *= 0.99;

      // Position update
      p.x += p.vx;
      p.y += p.vy;

      // Boundary wrap
      if (p.x < 0) p.x = this.canvas.width;
      if (p.x > this.canvas.width) p.x = 0;
      if (p.y < 0) p.y = this.canvas.height;
      if (p.y > this.canvas.height) p.y = 0;

      // Draw
      const alpha = p.opacity * (0.5 + Math.sin(Date.now() * 0.001 + i) * 0.3);
      this.ctx.beginPath();
      this.ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
      if (p.hue === 45) {
        this.ctx.fillStyle = `rgba(212, 175, 55, ${alpha})`;
      } else if (p.hue === 190) {
        this.ctx.fillStyle = `rgba(0, 245, 255, ${alpha * 0.6})`;
      } else {
        this.ctx.fillStyle = `rgba(180, 160, 140, ${alpha * 0.3})`;
      }
      this.ctx.fill();
    });

    // Draw connections
    this.drawConnections();

    this.animationId = requestAnimationFrame(() => this.animate());
  }

  drawConnections() {
    const maxDist = 120;
    this.ctx.strokeStyle = 'rgba(212, 175, 55, 0.08)';
    this.ctx.lineWidth = 0.5;

    for (let i = 0; i < this.particles.length; i++) {
      for (let j = i + 1; j < this.particles.length; j++) {
        const dx = this.particles[i].x - this.particles[j].x;
        const dy = this.particles[i].y - this.particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);

        if (dist < maxDist) {
          const opacity = (1 - dist / maxDist) * 0.08;
          this.ctx.globalAlpha = opacity;
          this.ctx.beginPath();
          this.ctx.moveTo(this.particles[i].x, this.particles[i].y);
          this.ctx.lineTo(this.particles[j].x, this.particles[j].y);
          this.ctx.stroke();
        }
      }
    }
    this.ctx.globalAlpha = 1;
  }

  destroy() {
    cancelAnimationFrame(this.animationId);
  }
}

// --- Neural Pathway Visualization ---
class NeuralPathways {
  constructor(container) {
    this.container = container;
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d');
    this.container.appendChild(this.canvas);
    this.nodes = [];
    this.connections = [];
    this.animationId = null;
    this.time = 0;
    this.resize();
    this.initNetwork();
    this.animate();
    window.addEventListener('resize', debounce(() => this.resize(), 150));
  }

  resize() {
    const rect = this.container.getBoundingClientRect();
    this.canvas.width = rect.width;
    this.canvas.height = rect.height;
  }

  initNetwork() {
    const width = this.canvas.width;
    const height = this.canvas.height;
    const nodeCount = 18;

    this.nodes = [];
    for (let i = 0; i < nodeCount; i++) {
      const angle = (i / nodeCount) * Math.PI * 2;
      const radius = Math.min(width, height) * 0.35;
      const cx = width / 2;
      const cy = height / 2;
      this.nodes.push({
        x: cx + Math.cos(angle) * radius * (0.6 + Math.random() * 0.4),
        y: cy + Math.sin(angle) * radius * (0.6 + Math.random() * 0.4),
        baseX: cx + Math.cos(angle) * radius,
        baseY: cy + Math.sin(angle) * radius,
        radius: 3 + Math.random() * 2,
        phase: Math.random() * Math.PI * 2,
        type: Math.random() > 0.6 ? 'gold' : 'cyan',
      });
    }

    // Create connections (neural pathways)
    this.connections = [];
    for (let i = 0; i < nodeCount; i++) {
      for (let j = i + 1; j < nodeCount; j++) {
        if (Math.random() < 0.25) {
          this.connections.push({
            from: i,
            to: j,
            progress: Math.random(),
            speed: 0.002 + Math.random() * 0.003,
            direction: Math.random() > 0.5 ? 1 : -1,
            intensity: 0.3 + Math.random() * 0.7,
          });
        }
      }
    }
  }

  animate() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.time += 16;

    // Draw connections with animated pulses
    this.connections.forEach(conn => {
      const a = this.nodes[conn.from];
      const b = this.nodes[conn.to];
      if (!a || !b) return;

      conn.progress += conn.speed * conn.direction;
      if (conn.progress > 1) conn.progress = 0;
      if (conn.progress < 0) conn.progress = 1;

      const px = a.x + (b.x - a.x) * conn.progress;
      const py = a.y + (b.y - a.y) * conn.progress;

      // Draw line
      this.ctx.beginPath();
      this.ctx.moveTo(a.x, a.y);
      this.ctx.lineTo(b.x, b.y);
      this.ctx.strokeStyle = `rgba(212, 175, 55, ${0.05 * conn.intensity})`;
      this.ctx.lineWidth = 0.8;
      this.ctx.stroke();

      // Draw pulse
      const pulseAlpha = Math.sin(conn.progress * Math.PI) * conn.intensity * 0.4;
      if (pulseAlpha > 0.1) {
        this.ctx.beginPath();
        this.ctx.arc(px, py, 3, 0, Math.PI * 2);
        this.ctx.fillStyle = `rgba(212, 175, 55, ${pulseAlpha})`;
        this.ctx.fill();

        // Glow
        this.ctx.shadowColor = '#d4af37';
        this.ctx.shadowBlur = 8;
        this.ctx.fill();
        this.ctx.shadowBlur = 0;
      }
    });

    // Draw nodes
    this.nodes.forEach((node, i) => {
      // Drift animation
      node.x = node.baseX + Math.sin(this.time * 0.0005 + node.phase) * 8;
      node.y = node.baseY + Math.cos(this.time * 0.0007 + node.phase) * 6;

      const pulse = Math.sin(this.time * 0.003 + node.phase) * 0.3 + 0.7;
      const radius = node.radius * pulse;

      // Outer glow
      this.ctx.beginPath();
      this.ctx.arc(node.x, node.y, radius * 2.5, 0, Math.PI * 2);
      const gradient = this.ctx.createRadialGradient(node.x, node.y, 0, node.x, node.y, radius * 2.5);
      if (node.type === 'gold') {
        gradient.addColorStop(0, 'rgba(212, 175, 55, 0.15)');
        gradient.addColorStop(1, 'rgba(212, 175, 55, 0)');
      } else {
        gradient.addColorStop(0, 'rgba(0, 245, 255, 0.1)');
        gradient.addColorStop(1, 'rgba(0, 245, 255, 0)');
      }
      this.ctx.fillStyle = gradient;
      this.ctx.fill();

      // Core
      this.ctx.beginPath();
      this.ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
      this.ctx.fillStyle = node.type === 'gold' ? '#d4af37' : '#00f5ff';
      this.ctx.fill();
    });

    this.animationId = requestAnimationFrame(() => this.animate());
  }

  destroy() {
    cancelAnimationFrame(this.animationId);
  }
}

// --- Core Visualization Particles ---
class CoreParticles {
  constructor(container) {
    this.container = container;
    this.particles = [];
    this.animationId = null;
    this.init();
    this.animate();
  }

  init() {
    for (let i = 0; i < 40; i++) {
      this.spawnParticle();
    }
  }

  spawnParticle() {
    const angle = Math.random() * Math.PI * 2;
    const radius = 40 + Math.random() * 50;
    this.particles.push({
      angle,
      radius,
      speed: 0.0005 + Math.random() * 0.0015,
      size: 1.5 + Math.random() * 2.5,
      opacity: 0.2 + Math.random() * 0.6,
      color: Math.random() > 0.5 ? '#d4af37' : '#00f5ff',
      life: 1,
      decay: 0.0005 + Math.random() * 0.001,
    });
  }

  animate() {
    const ctx = this.container.getContext('2d');
    if (!ctx) return;

    // Clear
    ctx.clearRect(0, 0, this.container.width, this.container.height);

    const centerX = this.container.width / 2;
    const centerY = this.container.height / 2;

    this.particles.forEach((p, i) => {
      p.angle += p.speed;
      p.life -= p.decay;
      p.radius += 0.02;

      if (p.life <= 0 || p.radius > 100) {
        this.particles.splice(i, 1);
        this.spawnParticle();
        return;
      }

      const x = centerX + Math.cos(p.angle) * p.radius;
      const y = centerY + Math.sin(p.angle) * p.radius;

      ctx.beginPath();
      ctx.arc(x, y, p.size, 0, Math.PI * 2);
      ctx.fillStyle = p.color.replace(')', `, ${p.opacity * p.life})`).replace('rgb', 'rgba');
      ctx.fill();

      // Glow
      ctx.shadowColor = p.color;
      ctx.shadowBlur = 6;
      ctx.fill();
      ctx.shadowBlur = 0;
    });

    this.animationId = requestAnimationFrame(() => this.animate());
  }

  destroy() {
    cancelAnimationFrame(this.animationId);
  }
}

// --- Boot Sequence ---
async function runBootSequence() {
  cacheDOM();
  const bootScreen = DOM.bootScreen;
  const bootText = DOM.bootText;
  const bootProgress = DOM.bootProgressBar;

  const steps = [
    { text: 'INITIALIZING NEURAL CORE...', progress: 15, delay: 400 },
    { text: 'ESTABLISHING SECURE LINK...', progress: 35, delay: 500 },
    { text: 'LOADING ALFRED PERSONA MATRIX...', progress: 55, delay: 600 },
    { text: 'SYNCING LONG-TERM MEMORY...', progress: 75, delay: 500 },
    { text: 'CALIBRATING THREAT ASSESSMENT...', progress: 90, delay: 400 },
    { text: 'ALL SYSTEMS OPERATIONAL', progress: 100, delay: 300 },
  ];

  for (const step of steps) {
    bootText.textContent = step.text;
    bootProgress.style.width = `${step.progress}%`;
    await new Promise(r => setTimeout(r, step.delay));
  }

  await new Promise(r => setTimeout(r, 500));

  bootScreen.classList.add('hidden');
  DOM.app.classList.remove('hidden');

  // Start app initialization
  initializeApp();
}

// --- Clock ---
function updateClock() {
  const now = new Date();
  DOM.clockTime.textContent = now.toLocaleTimeString('en-GB', { hour12: false });
  DOM.clockDate.textContent = now.toISOString().split('T')[0].replace(/-/g, '.');
}

// --- Session Timer ---
function updateSessionTimer() {
  const elapsed = Date.now() - State.sessionStart;
  DOM.statSession.textContent = formatDuration(elapsed) + 'h';
  const pct = Math.min(100, (elapsed / 3600000) * 20); // 5 hours = 100%
  DOM.memoryTimeFill.style.width = `${pct}%`;
}

// --- Stats Fetching ---
async function fetchStats() {
  try {
    const [statusRes, memoryRes] = await Promise.all([
      fetch('/api/status').catch(() => null),
      fetch('/memory/stats').catch(() => null),
    ]);

    if (statusRes?.ok) {
      const status = await statusRes.json();
      State.latency = status.latency_ms || 0;
      DOM.latencyValue.textContent = State.latency;
    }

    if (memoryRes?.ok) {
      const memory = await memoryRes.json();
      State.messageCount = memory.conversation_count || 0;
      State.factCount = memory.fact_count || 0;
      DOM.statMessages.textContent = State.messageCount;
      DOM.statFacts.textContent = State.factCount;
      DOM.memoryMsgFill.style.width = `${Math.min(100, State.messageCount * 2)}%`;
      DOM.memoryFactFill.style.width = `${Math.min(100, State.factCount * 5)}%`;
    }

    // Update vitals
    DOM.vitalCortex.textContent = '96%';
    DOM.fillCortex.style.width = '96%';
    DOM.vitalMemory.textContent = `${Math.min(99, 42 + State.factCount * 2)}%`;
    DOM.fillMemory.style.width = `${Math.min(99, 42 + State.factCount * 2)}%`;
    DOM.vitalReasoning.textContent = '88%';
    DOM.fillReasoning.style.width = '88%';
    DOM.vitalLink.textContent = 'ENCRYPTED';
    DOM.fillLink.style.width = '100%';

  } catch (e) {
    console.warn('Stats fetch failed:', e);
  }
}

// --- Chat System ---
async function sendMessage(text) {
  if (State.isProcessing || !text.trim()) return;

  const messageText = text.trim();
  State.isProcessing = true;
  setInputState('processing');

  // Add user message
  appendMessage('user', messageText);

  // Clear input
  DOM.chatInput.value = '';
  DOM.chatInput.style.height = 'auto';

  // Use WebSocket if connected, fallback to HTTP
  if (State.wsConnected && State.ws && State.ws.readyState === WebSocket.OPEN) {
    sendWebSocketMessage({
      type: 'chat',
      prompt: messageText
    });
    // Send ping for latency measurement
    sendWebSocketMessage({
      type: 'ping',
      timestamp: Date.now()
    });
  } else {
    // Fallback to HTTP
    await sendMessageHTTP(messageText);
  }
}

async function sendMessageHTTP(messageText) {
  const startTime = performance.now();

  try {
    const response = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: messageText }),
    });

    const latency = Math.round(performance.now() - startTime);
    State.latency = latency;
    DOM.latencyValue.textContent = latency;

    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: 'Unknown error' }));
      throw new Error(error.detail || `HTTP ${response.status}`);
    }

    const data = await response.json();
    appendMessage('assistant', data.response);

    // Update memory stats after successful exchange
    State.messageCount += 2;
    DOM.statMessages.textContent = State.messageCount;
    DOM.memoryMsgFill.style.width = `${Math.min(100, State.messageCount * 2)}%`;

    // Occasionally update fact count from server
    if (State.messageCount % 4 === 0) {
      fetchStats();
    }

    // Simulate threat assessment variation
    updateThreatLevel();

  } catch (error) {
    appendMessage('assistant', `⚠ Transmission failed: ${error.message}`, true);
    showToast('TRANSMISSION ERROR', error.message, 'error');
  } finally {
    State.isProcessing = false;
    setInputState('ready');
    DOM.chatInput.focus();
  }
}

function appendMessage(role, text, isError = false) {
  const scroll = DOM.chatScroll;
  const msg = document.createElement('div');
  msg.className = `message ${role}`;

  const now = new Date();
  const timeStr = now.toLocaleTimeString('en-GB', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });

  const avatar = role === 'user' ? 'YOU' : 'ALFRED';
  const sender = role === 'user' ? 'MASTER WAYNE' : 'ALFRED PENNYWORTH';

  msg.innerHTML = `
    <div class="message-avatar">${avatar}</div>
    <div class="message-content">
      <div class="message-header">
        <span class="message-sender">${sender}</span>
        <span class="message-time">${timeStr}</span>
      </div>
      <div class="message-text${isError ? ' error' : ''}">${escapeHtml(text)}</div>
    </div>
  `;

  scroll.appendChild(msg);
  scroll.scrollTop = scroll.scrollHeight;

  // Limit message count in DOM
  const messages = scroll.querySelectorAll('.message');
  if (messages.length > 100) {
    messages[0].remove();
  }
}

function showTypingIndicator() {
  const scroll = DOM.chatScroll;
  const id = 'typing-' + Date.now();
  const typing = document.createElement('div');
  typing.className = 'message assistant typing-indicator';
  typing.id = id;
  typing.innerHTML = `
    <div class="message-avatar">ALFRED</div>
    <div class="message-content">
      <div class="typing-indicator">
        <span class="typing-dots"><span></span><span></span><span></span></span>
        <span>PROCESSING NEURAL PATHWAYS</span>
      </div>
    </div>
  `;
  scroll.appendChild(typing);
  scroll.scrollTop = scroll.scrollHeight;
  return id;
}

function hideTypingIndicator(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function setInputState(state) {
  const wrapper = DOM.inputWrapper;
  const sendBtn = DOM.sendBtn;
  const hint = DOM.hintText;

  wrapper.classList.remove('processing', 'ready', 'error');

  switch (state) {
    case 'processing':
      wrapper.classList.add('processing');
      sendBtn.disabled = true;
      hint.textContent = 'PROCESSING — NEURAL PATHWAYS ACTIVE';
      break;
    case 'ready':
      wrapper.classList.add('ready');
      sendBtn.disabled = false;
      hint.textContent = 'AWAITING INPUT — ALL SYSTEMS SECURE';
      break;
    case 'error':
      wrapper.classList.add('error');
      sendBtn.disabled = false;
      hint.textContent = 'TRANSMISSION FAILED — RETRY AVAILABLE';
      break;
  }
}

// --- Threat Assessment ---
function updateThreatLevel() {
  // Simulate threat level based on various factors
  let threat = 5; // Base minimal

  // Add some variation
  threat += (Math.random() - 0.5) * 10;
  threat = Math.max(0, Math.min(100, threat));

  State.threatLevel = threat;
  DOM.threatFill.style.width = `${threat}%`;

  const labels = [
    [0, 15, 'MINIMAL'],
    [15, 35, 'LOW'],
    [35, 60, 'ELEVATED'],
    [60, 80, 'HIGH'],
    [80, 101, 'CRITICAL'],
  ];

  const level = labels.find(([min, max]) => threat >= min && threat < max);
  DOM.threatValue.textContent = level ? level[2] : 'MINIMAL';
  DOM.threatValue.style.color = threat > 60 ? 'var(--danger-1)' : threat > 35 ? 'var(--amber-1)' : 'var(--gold-1)';
}

// --- Planning Panel Functions ---
async function fetchPlans() {
  try {
    const res = await fetch('/api/plans');
    if (res.ok) {
      const data = await res.json();
      State.plans = data.plans || [];
      renderPlans();
      updatePlanStats();
    }
  } catch (e) {
    console.warn('Failed to fetch plans:', e);
  }
}

async function createPlan(title, description, steps = []) {
  try {
    const res = await fetch('/api/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, description, steps }),
    });

    if (res.ok) {
      const data = await res.json();
      State.plans = data.plans || State.plans;
      renderPlans();
      updatePlanStats();
      showToast('PLAN CREATED', title, 'success');
      return data.plan;
    } else {
      const error = await res.json().catch(() => ({}));
      showToast('PLAN ERROR', error.error || 'Failed to create plan', 'error');
    }
  } catch (e) {
    console.error('Failed to create plan:', e);
    showToast('PLAN ERROR', e.message, 'error');
  }
  return null;
}

async function generatePlanAI(prompt) {
  /**
   * AI-driven plan generation - Alfred analyzes the prompt and creates an autonomous plan.
   * e.g., "Alfred, prepare the Batmobile for patrol" -> auto-generates a 4-step checklist
   */
  try {
    showToast('PLAN GENERATION', 'Alfred is analyzing your request...', 'info', 3000);

    const res = await fetch('/api/plan/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, auto_activate: true }),
    });

    const data = await res.json();

    if (data.status === 'generated') {
      State.plans = data.plans || State.plans;
      renderPlans();
      updatePlanStats();

      const plan = data.plan;
      showToast('PLAN GENERATED', `${plan.title} (${plan.steps.length} steps)`, 'success');

      return plan;
    } else if (data.status === 'no_plan_needed') {
      showToast('NO PLAN NEEDED', data.message, 'info', 4000);
      return null;
    } else {
      showToast('PLAN ERROR', data.message || 'Failed to generate plan', 'error');
      return null;
    }
  } catch (e) {
    console.error('AI plan generation failed:', e);
    showToast('PLAN ERROR', e.message, 'error');
    return null;
  }
}

async function chatWithPlanning(prompt) {
  /**
   * Combined chat with AI plan generation
   */
  try {
    const res = await fetch('/api/chat/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt }),
    });

    const data = await res.json();

    // Display the response
    appendMessage('assistant', data.response);

    // Show generated plan if any
    if (data.generated_plan) {
      showToast('PLAN GENERATED', `Alfred created: ${data.generated_plan.title}`, 'success');
      State.plans = [...State.plans];
      renderPlans();
      updatePlanStats();
    }

    return data;
  } catch (e) {
    console.error('Chat with planning failed:', e);
    appendMessage('assistant', `⚠ ${e.message}`, true);
    return null;
  }
}

async function activatePlan(planId) {
  try {
    const res = await fetch(`/api/plan/${planId}/activate`, { method: 'POST' });
    if (res.ok) {
      const data = await res.json();
      State.activePlanId = planId;
      renderPlans();
      updatePlanStats();
      showToast('PLAN ACTIVATED', 'Autonomous execution initiated', 'success');
      return data.plan;
    } else {
      const error = await res.json().catch(() => ({}));
      showToast('PLAN ERROR', error.error || 'Failed to activate plan', 'error');
    }
  } catch (e) {
    showToast('PLAN ERROR', e.message, 'error');
  }
  return null;
}

async function executePlanStep(planId, stepId) {
  try {
    const res = await fetch(`/api/plan/${planId}/step/${stepId}/execute`, { method: 'POST' });
    if (res.ok) {
      const data = await res.json();
      renderPlans();
      updatePlanStats();
      showToast('STEP COMPLETED', 'Action executed successfully', 'success');
      return data;
    } else {
      const error = await res.json().catch(() => ({}));
      // Check if step is already completed
      if (error.error === 'Step already completed') {
        showToast('STEP', 'Action already completed', 'info');
      } else {
        showToast('STEP ERROR', error.error || 'Failed to execute step', 'error');
      }
    }
  } catch (e) {
    showToast('STEP ERROR', e.message, 'error');
  }
  return null;
}

function renderPlans() {
  if (!DOM.plansList) return;

  // Filter to only show active, non-completed plans
  const activePlans = State.plans.filter(p => p.completed === false && p.paused === false);
  const completedPlans = State.plans.filter(p => p.completed === true);

  if (activePlans.length === 0) {
    DOM.plansList.innerHTML = '<div class="plan-placeholder">No active plans. Ask Alfred to create one.</div>';
    return;
  }

  DOM.plansList.innerHTML = '';
  activePlans.forEach(plan => {
    const planEl = document.createElement('div');
    planEl.className = `plan-item ${plan.active ? 'active' : ''}`;
    planEl.dataset.id = plan.id;

    const completedSteps = plan.steps?.filter(s => s.completed).length || 0;
    const totalSteps = plan.steps?.length || 0;

    planEl.innerHTML = `
      <div class="plan-header ${plan.active ? 'active' : ''}">
        <span class="plan-title">${plan.title || 'Untitled Plan'}${plan.active ? '...' : ''}</span>
        <div class="plan-actions">
          ${plan.active ? `<button class="plan-btn-sm execute-step" aria-label="Execute next step" title="Execute Next Step"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="20 6 9 17 4 12"/></svg></button>` : ''}
          ${totalSteps > 0 ? `<button class="plan-btn-sm activate-plan" aria-label="Activate plan" title="Activate"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M5 12h14"/><path d="M12 5v14"/></svg></button>` : ''}
          <button class="plan-btn-sm close-plan" aria-label="Close plan" title="Close">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><line x1="18" y1="6" x2="6" y2="18"/></svg>
          </button>
        </div>
      </div>
      ${plan.steps ? renderPlanSteps(plan.steps, plan.id) : ''}
    `;

    // Add event listeners
    planEl.querySelector('.activate-plan')?.addEventListener('click', () => activatePlan(plan.id));
    planEl.querySelector('.execute-step')?.addEventListener('click', () => executePlanStep(plan.id, plan.activeStep));
    planEl.querySelector('.close-plan')?.addEventListener('click', () => closePlan(plan.id));

    DOM.plansList.appendChild(planEl);
  });

  // Add completed plans section
  if (completedPlans.length > 0) {
    const completedSection = document.createElement('div');
    completedSection.className = 'completed-plans-section';
    completedSection.innerHTML = `
      <div class="panel-divider"></div>
      <div class="completed-plans-title">COMPLETED PLANS</div>
      ${completedPlans.slice(0, 3).map(p => `
        <div class="completed-plan-item">
          <span class="completed-plan-title">${p.title || 'Untitled'}</span>
          <span class="completed-plan-date">${new Date(p.created_at).toLocaleDateString('en-GB')}</span>
        </div>
      `).join('')}
    `;
    DOM.plansList.appendChild(completedSection);
  }
}

function renderPlanSteps(steps, planId) {
  if (!steps || steps.length === 0) return '';

  return `<div class="plan-steps">
    ${steps.map(step => `
      <div class="step-item ${step.completed ? 'completed' : ''}" data-step-id="${step.id}">
        <div class="step-checkbox ${step.completed ? 'checked' : ''}" onclick="window.handleStepClick('${step.id}', '${planId}')"></div>
        <div class="step-description">${step.description || 'Pending action'}</div>
        ${step.completed ? `<div class="step-timestamp">${new Date(step.completed_at || step.created_at).toLocaleTimeString('en-GB', {hour12: false})}</div>` : ''}
      </div>
    `).join('')}
  </div>`;
}

function updatePlanStats() {
  const activeCount = State.plans.filter(p => p.completed === false && p.paused === false).length;
  const completedCount = State.plans.filter(p => p.completed === true).length;
  DOM.planActiveCount.textContent = `${activeCount} ACTIVE`;
  DOM.planCompleteCount.textContent = completedCount > 0 ? `COMPLETED: ${completedCount}` : 'COMPLETED';
}

function closePlan(planId) {
  State.plans = State.plans.filter(p => p.id !== planId);
  if (State.activePlanId === planId) State.activePlanId = null;
  renderPlans();
  updatePlanStats();
  showToast('PLAN CLOSED', 'Removed from active plans', 'info');
}

window.handleStepClick = function(stepId, planId) {
  // This will be called from the checkbox click
  const plan = State.plans.find(p => p.id === planId);
  if (plan && plan.active) {
    executePlanStep(planId, stepId);
  }
};

// --- Directive Animation ---
function animateDirectives() {
  const items = $$('.directives li');
  items.forEach((item, i) => {
    const directive = State.directives[i];
    const stateEl = item.querySelector('.d-state');
    if (directive.active) {
      stateEl.classList.add('active');
      // Stagger activation
      setTimeout(() => stateEl.classList.add('active'), i * 150);
    }
  });
}

// --- Keyboard Shortcuts ---
function handleKeyboard(e) {
  // Ignore if typing in input
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') {
    // Allow Ctrl+Enter to send
    if (e.key === 'Enter' && !e.shiftKey && e.ctrlKey) {
      e.preventDefault();
      sendMessage(DOM.chatInput.value);
    }
    return;
  }

  switch (true) {
    case e.key === 'd' && e.ctrlKey:
      e.preventDefault();
      toggleDensity();
      break;
    case e.key === 'v' && e.ctrlKey:
      e.preventDefault();
      toggleVoice();
      break;
    case e.key === 'n' && e.ctrlKey && e.shiftKey:
      // Ctrl+Shift+N: AI-driven plan generation
      e.preventDefault();
      showPrompt('AI PLAN GENERATOR', 'Enter request for Alfred to create a plan:', (prompt) => {
        if (prompt) generatePlanAI(prompt);
      });
      break;
    case e.key === 'n' && e.ctrlKey:
      e.preventDefault();
      createPlan('New Plan', 'Generated by Alfred');
      break;
    case e.key === 'l' && e.ctrlKey:
      e.preventDefault();
      clearChat();
      break;
    case e.key === 'e' && e.ctrlKey:
      e.preventDefault();
      exportChat();
      break;
    case e.key === 'p' && e.ctrlKey && e.shiftKey:
      e.preventDefault();
      purgeMemory();
      break;
    case e.key === 'Escape':
      DOM.chatInput.blur();
      break;
    case e.key === '/' && !e.ctrlKey:
      e.preventDefault();
      DOM.chatInput.focus();
      break;
  }
}

function toggleDensity() {
  State.density = State.density === 'standard' ? 'compact' : 'standard';
  document.documentElement.setAttribute('data-density', State.density);
  showToast('INTERFACE DENSITY', State.density === 'compact' ? 'Compact mode enabled' : 'Standard mode enabled', 'info');
}

// --- Voice Recognition ---
let recognition = null;

function toggleVoice() {
  State.voiceEnabled = !State.voiceEnabled;
  DOM.voiceToggle.classList.toggle('active', State.voiceEnabled);

  if (State.voiceEnabled) {
    startVoiceRecognition();
  } else {
    stopVoiceRecognition();
  }
}

function startVoiceRecognition() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    showToast('VOICE ERROR', 'Voice recognition not supported in this browser.', 'error');
    State.voiceEnabled = false;
    DOM.voiceToggle.classList.remove('active');
    return;
  }

  recognition = new SpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = 'en-GB';

  recognition.onstart = () => {
    showToast('VOICE INPUT', 'System listening, sir.', 'success');
  };

  recognition.onresult = (event) => {
    let interimTranscript = '';
    let finalTranscript = '';

    for (let i = event.resultIndex; i < event.results.length; ++i) {
      if (event.results[i].isFinal) {
        finalTranscript += event.results[i][0].transcript;
      } else {
        interimTranscript += event.results[i][0].transcript;
      }
    }

    if (finalTranscript.trim()) {
      DOM.chatInput.value = finalTranscript.trim();
      sendMessage(finalTranscript.trim());
      // Optionally stop listening after a command is processed
      // stopVoiceRecognition();
    } else {
      // Optional: Update input with interim results
      // DOM.chatInput.value = interimTranscript;
    }
  };

  recognition.onerror = (event) => {
    console.error('Speech recognition error', event.error);
    showToast('VOICE ERROR', 'Recognition failed: ' + event.error, 'error');
    stopVoiceRecognition();
  };

  recognition.onend = () => {
    if (State.voiceEnabled) {
      recognition.start(); // Restart if still enabled
    }
  };

  recognition.start();
}

function stopVoiceRecognition() {
  if (recognition) {
    recognition.stop();
    recognition = null;
    showToast('VOICE INPUT', 'Voice input deactivated.', 'info');
  }
  State.voiceEnabled = false;
  DOM.voiceToggle.classList.remove('active');
}

function clearChat() {
  DOM.chatScroll.innerHTML = '';
  showToast('CONVERSATION CLEARED', 'Neural pathway reset', 'warning');
}

function exportChat() {
  const messages = $$('.message', DOM.chatScroll);
  const data = [...messages].map(m => ({
    role: m.classList.contains('user') ? 'user' : 'assistant',
    sender: m.querySelector('.message-sender')?.textContent,
    time: m.querySelector('.message-time')?.textContent,
    text: m.querySelector('.message-text')?.textContent,
  }));
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `alfred-session-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('EXPORT COMPLETE', 'Conversation saved to secure storage', 'success');
}

async function purgeMemory() {
  if (!confirm('Purge all session memory? This action cannot be undone.')) return;

  try {
    const res = await fetch('/memory/purge', { method: 'POST' });
    if (res.ok) {
      State.messageCount = 0;
      State.factCount = 0;
      DOM.statMessages.textContent = '0';
      DOM.statFacts.textContent = '0';
      DOM.memoryMsgFill.style.width = '0%';
      DOM.memoryFactFill.style.width = '0%';
      clearChat();
      showToast('MEMORY PURGED', 'All session data erased', 'warning');
    }
  } catch (e) {
    showToast('PURGE FAILED', e.message, 'error');
  }
}

// --- Input Auto-resize ---
function setupInputResize() {
  const input = DOM.chatInput;
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 140) + 'px';
  });

  // Enter to send, Shift+Enter for newline
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.ctrlKey) {
      e.preventDefault();
      sendMessage(input.value);
    }
  });
}

// --- Initialize DOM References ---
function cacheDOM() {
  DOM.bootScreen = $('#boot-screen');
  DOM.bootText = $('#boot-text');
  DOM.bootProgressBar = $('#boot-progress-bar');
  DOM.app = $('#app');
  DOM.atmosphere = $('#atmosphere');
  DOM.particleCanvas = $('#particle-canvas');
  DOM.pathwayCanvas = $('#pathway-canvas');
  DOM.coreVisualization = $('#core-visualization');
  DOM.coreParticles = $('#core-particles');

  DOM.logoMark = $('#logo-mark');
  DOM.statusRing = $('#status-ring');
  DOM.coreStatus = $('#core-status');
  DOM.statusIndicator = $('#status-indicator');
  DOM.statusText = $('#status-text');
  DOM.latencyValue = $('#latency-value');
  DOM.latencyDisplay = $('#latency-display');
  DOM.clockTime = $('#clock-time');
  DOM.clockDate = $('#clock-date');
  DOM.themeToggle = $('#theme-toggle');
  DOM.voiceToggle = $('#voice-toggle');
  DOM.purgeBtn = $('#purge-btn');

  DOM.vitalsBadge = $('#vitals-badge');
  DOM.vitalCortex = $('#vital-cortex');
  DOM.fillCortex = $('#fill-cortex');
  DOM.vitalMemory = $('#vital-memory');
  DOM.fillMemory = $('#fill-memory');
  DOM.vitalReasoning = $('#vital-reasoning');
  DOM.fillReasoning = $('#fill-reasoning');
  DOM.vitalLink = $('#vital-link');
  DOM.fillLink = $('#fill-link');

  DOM.statMessages = $('#stat-messages');
  DOM.statFacts = $('#stat-facts');
  DOM.statSession = $('#stat-session');
  DOM.memoryMsgFill = $('#memory-msg-fill');
  DOM.memoryFactFill = $('#memory-fact-fill');
  DOM.memoryTimeFill = $('#memory-time-fill');

  DOM.chatScroll = $('#chat-scroll');
  DOM.chatInput = $('#chat-input');
  DOM.sendBtn = $('#send-btn');
  DOM.clearChat = $('#clear-chat');
  DOM.exportChat = $('#export-chat');
  DOM.attachBtn = $('#attach-btn');
  DOM.inputWrapper = $('#input-wrapper');
  DOM.hintText = $('#hint-text');
  DOM.chatDot = $('#chat-dot');
  DOM.chatState = $('#chat-state');

  DOM.toastContainer = $('#toast-container');

  // Planning panel elements
  DOM.createPlanBtn = $('#create-plan-btn');
  DOM.planningPanel = $('#planning-panel');
  DOM.planActiveCount = $('#plan-active-count');
  DOM.planCompleteCount =$('#plan-complete-count');
  DOM.plansList = $('#plans-list');

  // Modal prompt elements
  DOM.promptModal = $('#prompt-modal');
  DOM.promptModalOverlay = DOM.promptModal?.querySelector('.modal-backdrop');
  DOM.promptModalContainer = DOM.promptModal?.querySelector('.modal-container');
  DOM.promptModalTitle = DOM.promptModal?.querySelector('.modal-title');
  DOM.promptModalClose = DOM.promptModal?.querySelector('.modal-close');
  DOM.promptInput = DOM.promptModal?.querySelector('#prompt-input');
  DOM.promptCancelBtn = DOM.promptModal?.querySelector('#modal-cancel');
  DOM.promptGenerateBtn = DOM.promptModal?.querySelector('#modal-generate');
}

// --- Main App Initialization ---
async function initializeApp() {
  cacheDOM();

  // Initialize visual systems
  new ParticleAtmosphere(DOM.particleCanvas);
  new NeuralPathways(DOM.pathwayCanvas);

  // Core particles canvas
  const coreParticleCanvas = document.createElement('canvas');
  coreParticleCanvas.width = DOM.coreVisualization.clientWidth;
  coreParticleCanvas.height = DOM.coreVisualization.clientHeight;
  DOM.coreParticles.appendChild(coreParticleCanvas);
  new CoreParticles(coreParticleCanvas);

  // Handle core resize
  const resizeObserver = new ResizeObserver(() => {
    coreParticleCanvas.width = DOM.coreVisualization.clientWidth;
    coreParticleCanvas.height = DOM.coreVisualization.clientHeight;
  });
  resizeObserver.observe(DOM.coreVisualization);

  // Start clock
  updateClock();
  setInterval(updateClock, 1000);

  // Session timer
  updateSessionTimer();
  setInterval(updateSessionTimer, 5000);

  // Fetch stats periodically
  await fetchStats();
  setInterval(fetchStats, 15000);

  // Animate directives
  animateDirectives();

  // Setup chat
  setupInputResize();
  DOM.sendBtn.addEventListener('click', () => sendMessage(DOM.chatInput.value));
  DOM.clearChat.addEventListener('click', clearChat);
  DOM.exportChat.addEventListener('click', exportChat);
  DOM.purgeBtn.addEventListener('click', purgeMemory);
  DOM.themeToggle.addEventListener('click', toggleDensity);
  DOM.voiceToggle.addEventListener('click', toggleVoice);
  DOM.createPlanBtn.addEventListener('click', () => createPlan('New Plan', 'Generated by Alfred'));

  // Keyboard shortcuts
  document.addEventListener('keydown', handleKeyboard);

  // Initialize planning
  fetchPlans();

  // Initialize WebSocket connection
  updateConnectionStatus('connecting');
  connectWebSocket();

  // Periodic ping for latency
  setInterval(() => {
    if (State.wsConnected) {
      sendWebSocketMessage({
        type: 'ping',
        timestamp: Date.now()
      });
    }
  }, 10000);

  // Focus input
  DOM.chatInput.focus();

  // Welcome message
  setTimeout(() => {
    appendMessage('assistant', 'Good evening, Master Wayne. All systems nominal. Neural link established. I am at your service. Need assistance with anything from Batcave maintenance to patrol preparation.');
    showToast('NEURAL LINK ESTABLISHED', 'Alfred Neural Interface v2.0 online - AI Plan Generation available (Ctrl+Shift+N)', 'success');
  }, 800);

  // Threat level updates
  updateThreatLevel();
  setInterval(updateThreatLevel, 8000);

  // Update hint text on focus/blur
  DOM.chatInput.addEventListener('focus', () => {
    DOM.hintText.textContent = 'TRANSMITTING TO ALFRED';
  });
  DOM.chatInput.addEventListener('blur', () => {
    DOM.hintText.textContent = 'AWAITING INPUT — ALL SYSTEMS SECURE';
  });
}

// --- Modal Prompt Dialog ---
function showPrompt(title, message, callback) {
  if (!DOM.promptModal) {
    console.error('Prompt modal not found in DOM');
    return;
  }

  // Update modal content
  DOM.promptModalTitle.textContent = title;
  DOM.promptInput.value = message ? message : '';
  DOM.promptInput.focus();

  // Show modal
  DOM.promptModal.classList.remove('hidden');
  DOM.promptModal.classList.add('active');

  // Auto-select text if there's existing content
  if (DOM.promptInput.value) {
    DOM.promptInput.select();
  }

  function closeModal() {
    // Hide modal with animation
    if (DOM.promptModalOverlay) {
      DOM.promptModalOverlay.classList.add('loading');
    }
    DOM.promptModal.classList.remove('active');
    setTimeout(() => {
      DOM.promptModal.classList.add('hidden');
    }, 200);
  }

  function cleanup() {
    DOM.promptInput.value = '';
    closeModal();
  }

  // Keyboard handlers
  DOM.promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      cleanup();
    }
  });

  DOM.promptGenerateBtn.addEventListener('click', () => {
    const value = DOM.promptInput.value.trim();
    if (value) {
      cleanup();
      callback(value);
    }
  }, { once: true });

  DOM.promptCancelBtn.addEventListener('click', () => {
    cleanup();
  }, { once: true });

  DOM.promptModalClose.addEventListener('click', () => {
    cleanup();
  }, { once: true });

  // Close on backdrop click
  DOM.promptModalOverlay?.addEventListener('click', (e) => {
    if (e.target === DOM.promptModalOverlay) {
      cleanup();
    }
  }, { once: true });

  // Press Enter on input to generate
  DOM.promptInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      const value = DOM.promptInput.value.trim();
      if (value) {
        cleanup();
        callback(value);
      }
    }
  });
}

// --- Entry Point ---
document.addEventListener('DOMContentLoaded', () => {
  // Check if boot screen should be shown (always show for dramatic effect)
  runBootSequence();
});

// Handle visibility change (pause animations when tab hidden)
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    // Could pause animations here
  } else {
    // Resume
    fetchStats();
  }
});

// Error boundary
window.addEventListener('error', (e) => {
  console.error('Interface error:', e.error);
  showToast('SYSTEM ERROR', e.error?.message || 'Unknown error', 'error');
});

window.addEventListener('unhandledrejection', (e) => {
  console.error('Unhandled rejection:', e.reason);
  showToast('PROMISE REJECTION', String(e.reason), 'error');
});