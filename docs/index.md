# Pramaan -- documentation

Checks social-media posts in Marathi, Hindi, Tamil, Bengali and English (FastAPI + Chrome extension).

This directory is a wiki maintained by an LLM: linked markdown pages, nothing outside the
repository. The rules are in [`CLAUDE.md`](CLAUDE.md).

## Start here

1. [[verdict-and-evidence]] -- how a verdict is decided, and what must not change
2. [[demo]] -- run it and show it

---

## concepts

_No pages yet._

## architecture

_No pages yet._

## subsystems

- [[verdict-and-evidence]] -- evidence search, ratings, scoring rules and their traps

## decisions

_No pages yet._

## reference

_No pages yet._

## operations

- [[demo]] -- start the API and extension, and posts tested for a live demo

## history

_No pages yet._

---

## Using this wiki

```
/docs-sync     right after a deploy or release -- reads only what changed since verified_at
/docs-lint     integrity check (orphans, broken links, broken sources, stale, unverified)
/docs-query    ask the docs. If it is not there, the answer says so
/docs-status   commits not yet reflected, stale pages, recent work
```

Every page carries `verified_at`, the commit it was checked against. Change code, run
`/docs-sync`.
