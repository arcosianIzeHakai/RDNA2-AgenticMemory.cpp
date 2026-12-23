function _mstyDurableChatHeaders(providerKind, source, originalHeaders) {
  // The managed local provider is always in scope. For Msty's OpenAI-
  // compatible provider, attach identity only when its configured endpoint is
  // loopback; never send local chat IDs to a hosted provider.
  const endpoint = source?.inferenceEndpoint;
  let loopback = false;
  if (typeof endpoint === "string" && endpoint.length <= 4096) {
    try {
      const parsed = new URL(endpoint.includes("://") ? endpoint : `http://${endpoint}`);
      loopback = ["localhost", "127.0.0.1", "::1", "[::1]"].includes(parsed.hostname.toLowerCase());
    } catch { /* malformed and non-local endpoints get no identity headers */ }
  }
  if (providerKind !== "llamacpp" && !loopback) return originalHeaders;
  const conversationId = source?.conversationId;
  const chatSplitId = source?.chatSplitId;
  if (typeof conversationId !== "string" || typeof chatSplitId !== "string" || !conversationId.trim() || !chatSplitId.trim()) return originalHeaders;
  const identity = conversationId + ":" + chatSplitId;
  if (conversationId.length > 1024 || chatSplitId.length > 512 || identity.length > 1024 || /[^\x21-\x7e]/.test(identity)) throw new Error("The saved local conversation identity is invalid");
  const next = originalHeaders && typeof originalHeaders.entries === "function"
    ? Object.fromEntries(originalHeaders.entries()) : { ...originalHeaders };
  for (const key of Object.keys(next)) {
    if (["x-conversation-id", "x-llama-profile-id", "x-llama-conversation-id", "x-llama-branch-id"].includes(key.toLowerCase())) delete next[key];
  }
  next["X-Conversation-Id"] = identity;
  // Preserve Msty's stable chat and split identities separately so the
  // runtime archive can follow edits/branches without parsing a composite ID.
  next["X-Llama-Profile-Id"] = "msty-local";
  next["X-Llama-Conversation-Id"] = conversationId;
  next["X-Llama-Branch-Id"] = chatSplitId;
  return next;
}
