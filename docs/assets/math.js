"use strict";

renderMathInElement(document.querySelector("main"), { throwOnError: false });
if (location.hash) {
  document.fonts.ready.then(() => {
    document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
  });
}
