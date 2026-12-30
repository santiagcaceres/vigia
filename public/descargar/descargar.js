// La página de descarga de la app (sin usuario). Los botones andan aunque esto no cargue: acá solo se dice qué versión
// es, cuánto pesa y se pone primero la de la computadora que se está usando.
"use strict";
(function () {
  var ua = navigator.userAgent || "";
  var touchMac = /Macintosh/.test(ua) && navigator.maxTouchPoints > 1; // (un iPad se presenta como Mac)
  var byId = function (id) { return document.getElementById(id); };
  if (/Android|iPhone|iPad|iPod/i.test(ua) || touchMac) {
    byId("phone").hidden = false;
  } else if (/Macintosh/.test(ua)) {
    byId("windows").classList.remove("mine");
    byId("mac").classList.add("mine");
    byId("list").insertBefore(byId("mac"), byId("windows"));
  }
  fetch("/api/app/latest").then(function (r) { return r.ok ? r.json() : null; }).then(function (d) {
    if (!d || !d.version) return;
    var when = d.published_at ? new Date(d.published_at) : null;
    byId("version").textContent = "Última versión: " + d.version + (when && !isNaN(when)
      ? " · " + when.toLocaleDateString("es-UY", { day: "numeric", month: "long", year: "numeric" }) : "");
    ["windows", "mac"].forEach(function (k) {
      var card = byId(k);
      card.querySelector("[data-size]").textContent = d[k] ? " · " + Math.round(d[k] / 1e6) + " MB"
        : " · Esta versión todavía no está; probá más tarde";
      card.classList.toggle("none", !d[k]);
    });
  }).catch(function () { /* sin la versión: los botones quedan igual */ });
})();
