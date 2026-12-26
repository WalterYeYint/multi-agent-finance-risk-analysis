// CloudFront viewer-request function (default S3 behavior only): serve the
// React app's index.html for client-side routes. Ticker routes always rewrite
// (tickers can contain a dot, e.g. /t/BRK.B); otherwise paths with a file
// extension (/static/js/main.abc.js, /favicon.ico) pass through to S3.
function handler(event) {
  var request = event.request;
  var uri = request.uri;
  var last = uri.split('/').pop();
  if (uri.indexOf('/t/') === 0 || last.indexOf('.') === -1) {
    request.uri = '/index.html';
  }
  return request;
}
