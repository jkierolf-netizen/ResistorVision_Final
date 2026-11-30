
const CACHE_NAME = "resistorvision-smooth-v2-fdc679203361a407";

const APP_FILES = [
    "./",
    "./index.html",
    "./style.css",
    "./app.js",
    "./inference-worker.js",
    "./decoder.js",
    "./manifest.json",
    "./model_config.json",
    "./models/resistorvision.onnx",
    "./icons/icon-192.png",
    "./icons/icon-512.png"
];

self.addEventListener("install", event => {

    event.waitUntil(

        caches.open(CACHE_NAME)
            .then(cache => cache.addAll(APP_FILES))
    );

    self.skipWaiting();
});

self.addEventListener("activate", event => {

    event.waitUntil(

        caches.keys().then(keys =>

            Promise.all(

                keys.filter(
                    key =>
                        key.startsWith("resistorvision-") &&
                        key !== CACHE_NAME
                ).map(key => caches.delete(key))
            )
        )
    );

    self.clients.claim();
});

self.addEventListener("fetch", event => {

    if (event.request.method !== "GET" || new URL(event.request.url).origin !== self.location.origin)
        return;

    event.respondWith(

        caches.match(event.request).then(cached => {

            if (cached)
                return cached;

            return fetch(event.request).then(response => {

                if (
                    response.ok ||
                    response.type === "opaque"
                ) {

                    const copy = response.clone();

                    event.waitUntil(
                        caches.open(CACHE_NAME)
                            .then(cache =>
                                cache.put(event.request, copy)
                            )
                    );
                }

                return response;
            });
        })
    );
});
