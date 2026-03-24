const healthOutput = document.getElementById("health-output");
const ingestStatus = document.getElementById("ingest-status");
const chatStatus = document.getElementById("chat-status");
const messages = document.getElementById("messages");
const messageTemplate = document.getElementById("message-template");

function appendMessage(role, content) {
  const fragment = messageTemplate.content.cloneNode(true);
  const article = fragment.querySelector(".message");
  const roleNode = fragment.querySelector(".message-role");
  const bodyNode = fragment.querySelector(".message-body");

  article.classList.add(role);
  roleNode.textContent = role === "user" ? "You" : "Assistant";
  bodyNode.textContent = content;
  messages.appendChild(fragment);
  messages.scrollTop = messages.scrollHeight;
}

async function loadHealth() {
  healthOutput.textContent = "加载中...";
  try {
    const response = await fetch("/health");
    const data = await response.json();
    healthOutput.textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    healthOutput.textContent = `健康检查失败: ${error.message}`;
  }
}

document.getElementById("refresh-health").addEventListener("click", loadHealth);

document.getElementById("ingest-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  ingestStatus.textContent = "正在抓取网页并写入知识库...";

  const payload = {
    url: document.getElementById("ingest-url").value.trim(),
    collection_name: document.getElementById("ingest-collection").value.trim() || null,
  };

  try {
    const response = await fetch("/ingest/web", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "采集失败");
    }
    ingestStatus.textContent = `完成：写入 ${data.chunk_count} 个分片，集合 ${data.collection_name}`;
  } catch (error) {
    ingestStatus.textContent = `失败：${error.message}`;
  }
});

document.getElementById("chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const messageInput = document.getElementById("message-input");
  const content = messageInput.value.trim();
  if (!content) {
    return;
  }

  const payload = {
    user_id: document.getElementById("user-id").value.trim(),
    session_id: document.getElementById("session-id").value.trim(),
    collection_name: document.getElementById("chat-collection").value.trim() || null,
    message: content,
  };

  appendMessage("user", content);
  messageInput.value = "";
  chatStatus.textContent = "智能体思考中...";

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "对话失败");
    }
    appendMessage("assistant", data.answer);
    chatStatus.textContent = `当前会话：${data.session_id}`;
  } catch (error) {
    appendMessage("assistant", `请求失败：${error.message}`);
    chatStatus.textContent = "请求失败";
  }
});

appendMessage("assistant", "欢迎使用 Web Hybrid RAG Agent。先在左侧抓取网页，再开始提问。");
loadHealth();
