/** Pramaan MV3 background service worker (no actions registered yet). */

chrome.runtime.onInstalled.addListener(() => {
  // A context menu and side panel are not implemented; the popup is the only entry point.
});
