// Google Apps Script: paste into Extensions > Apps Script of an empty Google Sheet,
// then Deploy > New deployment > Web app (Execute as: Me, Who has access: Anyone).
// Each finished session appends 14 rows (8 MOS + 6 CMOS) to the first sheet.
// Get the CSV with File > Download > Comma-separated values.

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const body = JSON.parse(e.postData.contents);
    const fields = body.fields;
    const sheet = SpreadsheetApp.getActiveSpreadsheet().getSheets()[0];
    if (sheet.getLastRow() === 0) sheet.appendRow(fields.concat(["received"]));
    const now = new Date().toISOString();
    const rows = body.rows.slice(0, 50).map(r => fields.map(f => String(r[f] == null ? "" : r[f]).slice(0, 80)).concat([now]));
    if (rows.length) sheet.getRange(sheet.getLastRow() + 1, 1, rows.length, rows[0].length).setValues(rows);
    return ContentService.createTextOutput("ok");
  } finally {
    lock.releaseLock();
  }
}

function doGet() {
  return ContentService.createTextOutput("listening test endpoint is running");
}
