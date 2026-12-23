// Background service worker.
//
// The extension's UI lives in the side panel; this worker only makes the
// toolbar icon open that panel (a click also grants "activeTab", which the
// panel's Translate / Screenshot actions need).

chrome.sidePanel
  .setPanelBehavior({ openPanelOnActionClick: true })
  .catch((error) => console.error('sidePanel.setPanelBehavior failed:', error));
