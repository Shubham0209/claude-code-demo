# Claude Code Demo

This repo contains the custom slash commands, skills, and project template shared at the **Data Science Community presentation on Claude Code**.

Clone or copy any of these into your own `.claude/` folder to supercharge your Claude Code setup.

---

## What's Inside

```
.
├── CLAUDE-template.md     # Project config template (CLAUDE.md starter)
├── commands/              # Custom slash commands
└── skills/                # Reusable skill packages
```

---

## Slash Commands

Custom slash commands live in `.claude/commands/`. Invoke them in Claude Code with `/command-name`.

### `/commit`
Creates an atomic, conventional commit for your current changes.

- Stages only relevant files (skips `.env`, binaries, unrelated files)
- Writes a commit message using conventional commit tags: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`, `perf:`
- Supports monorepo scopes: `feat(api): ...`
- Captures AI context changes (e.g. updates to `.claude/` files) in the commit body

**Use when:** You want a clean, well-structured commit without thinking about the message format.

---

### `/create-prd`
Generates a Product Requirements Document (PRD) from a conversation about a feature or product idea.

- Interviews you with targeted questions to understand scope, users, and goals
- Produces a structured PRD with problem statement, user stories, success metrics, and open questions
- Saves the output as a markdown file in your project

**Use when:** Starting a new feature and you want to capture requirements before writing code.

---

### `/create-rules`
Generates a `CLAUDE.md` file by analysing your existing codebase.

- Scans your project structure, tech stack, and conventions
- Produces a `CLAUDE.md` that encodes your patterns so Claude understands the project on every new session
- Covers commands, architecture, naming conventions, error handling, and key files

**Use when:** Setting up Claude Code on an existing project for the first time.

---

### `/execute`
Executes an implementation plan step-by-step.

- Reads a plan file (e.g. from `/plan-feature`) and works through each task in order
- Marks tasks complete as it goes and pauses to surface blockers
- Keeps a tight feedback loop: implement → verify → next step

**Use when:** You have a feature plan and want Claude to drive the implementation autonomously.

---

### `/init-project`
Bootstraps a new project with sensible scaffolding.

- Creates the recommended folder structure for your project type
- Generates a `CLAUDE.md`, `.gitignore`, and starter files
- Gets the project into a runnable state from zero

**Use when:** Starting a brand new project and you want the skeleton set up quickly.

---

### `/learn`
Extracts reusable patterns from a completed task and saves them to your project memory.

- Analyses what just happened (code written, decisions made, approaches used)
- Identifies patterns worth encoding so future sessions don't repeat the same discovery
- Writes findings to `.claude/` as on-demand context

**Use when:** You just solved something tricky and want Claude to remember how you did it.

---

### `/plan-feature`
Creates a detailed implementation plan for a feature with deep codebase analysis.

- Reads your codebase to understand existing patterns, dependencies, and constraints
- Breaks the feature into ordered tasks with clear acceptance criteria
- Flags risks, edge cases, and architectural decisions upfront
- Produces a plan file that `/execute` can work through

**Use when:** Before starting a non-trivial feature — think first, code second.

---

### `/prime`
Primes Claude with a deep understanding of your codebase at the start of a session.

- Reads key files, entry points, and architecture docs
- Builds a mental model of the project so Claude doesn't ask obvious questions
- Summarises what it learned so you can verify it understood correctly

**Use when:** Starting a new session on a complex codebase and you want Claude to hit the ground running.

---

## Skills

Skills are modular packages that extend Claude Code with specialised knowledge and workflows. Install a skill by copying its folder into `.claude/skills/`.

### `agent-browser`
**Browser automation for web testing, form filling, screenshots, and data extraction.**

Gives Claude a full browser automation toolkit via the `agent-browser` CLI:

- Navigate pages, click elements, fill forms, select dropdowns
- Take screenshots (full page or element), record video, export to PDF
- Read element text, attributes, and state
- Intercept network requests and mock responses
- Manage cookies, localStorage, tabs, and iframes
- Emulate devices, viewports, geolocation, and offline mode
- Run JavaScript and wait for conditions

Works by taking a DOM snapshot to get element refs (`@e1`, `@e2`...) then interacting via those refs.

**Use when:** You need Claude to interact with a website or test a web UI.

---

### `e2e-test`
**End-to-end testing agent that fully exercises a web application and fixes bugs it finds.**

A multi-phase autonomous testing workflow:

1. **Research** — Launches three parallel sub-agents to map user journeys, understand the database schema, and hunt for bugs in the code
2. **Start app** — Spins up the dev server
3. **Plan** — Creates a task for every user journey found
4. **Test** — Walks through every journey: clicks every button, fills every form, takes screenshots at each step, validates the database after data-changing actions
5. **Fix** — When a bug is found, fixes it in the code, re-runs the step, confirms the fix
6. **Responsive** — Re-tests at mobile, tablet, and desktop viewports
7. **Report** — Produces a summary of journeys tested, screenshots captured, and issues found/fixed

Requires `agent-browser` (installed automatically if missing).

**Use when:** You've finished implementing a feature and want comprehensive validation before code review.

---

### `agentic-rag`
**Complete guide for building production-ready Agentic RAG pipelines with knowledge graphs.**

Covers everything from document extraction to a streaming FastAPI endpoint:

- **Document extraction** with [Docling](https://github.com/DS4SD/docling) — PDF, DOCX, PPTX, XLSX, HTML, audio (Whisper ASR)
- **Intelligent chunking** with `HybridChunker` — token-aware, structure-preserving
- **Dual storage** — Postgres + pgvector for vector search, Neo4j + Graphiti for knowledge graph
- **8-tool Pydantic AI agent** — vector search, graph search, hybrid search, document retrieval, entity relationships, temporal facts
- **FastAPI streaming** — Server-Sent Events with session management

Includes three patterns to choose from:

| Pattern | When to use | Setup time |
|---------|-------------|------------|
| Basic RAG | Simple Q&A, no relationships | 2-3 hours |
| Agentic RAG with tools | Multiple search strategies | 4-6 hours |
| Full Agentic RAG + Knowledge Graph | Entity relationships, temporal data | 8-12 hours |

Comes with setup scripts, Docker Compose config, `.env` template, and working code examples.

**Use when:** Building a document Q&A system, research assistant, or knowledge base that needs to reason over your data.

---

### `excalidraw-diagram`
**Creates professional Excalidraw diagrams that make visual arguments.**

Goes beyond boxes-and-labels to produce diagrams that genuinely communicate:

- Assesses depth required (conceptual vs. technical) before starting
- For technical diagrams: researches actual specs, event names, and data formats first
- Maps concepts to visual patterns: fan-out, convergence, tree, spiral, timeline, assembly-line
- Uses evidence artifacts (code snippets, JSON examples, real data) to prove accuracy and teach
- Builds complex diagrams section-by-section to stay within output limits
- Renders to PNG, visually inspects, and iterates until the result is correct
- Brand colours live in one file (`references/color-palette.md`) — edit once to apply everywhere

**Use when:** You want to visualise an architecture, workflow, or system in a way that genuinely teaches the viewer.

---

### `skill-creator`
**Guide for creating your own skills to extend Claude Code.**

A meta-skill that teaches you how to build skills:

- Explains the anatomy of a skill: `SKILL.md` frontmatter + body, `scripts/`, `references/`, `assets/`
- Walks through the 6-step creation process: understand → plan → initialise → edit → package → iterate
- Covers progressive disclosure design (metadata → SKILL.md → bundled resources) to keep context lean
- Includes `init_skill.py` to scaffold a new skill directory and `package_skill.py` to bundle it into a distributable `.skill` file
- Design patterns for multi-step workflows, output formats, and domain-specific knowledge

**Use when:** You have a repeated workflow or specialised domain that you want Claude to handle consistently.

---

### `pptx`
**Create, edit, read, and visually QA PowerPoint presentations.**

Full lifecycle skill for working with `.pptx` files:

- **Read**: Extract all text with `markitdown`, generate thumbnail grids for visual overview, inspect raw XML
- **Edit**: Unpack → modify slides → repack using the structured editing workflow in `editing.md`
- **Create from scratch**: Build decks programmatically with `pptxgenjs` (see `pptxgenjs.md`)
- **Design guidance**: Built-in opinionated advice on colour palettes, layouts, typography, and spacing to avoid AI-generated-looking slides
- **QA**: Content check via `markitdown`, visual QA via sub-agents inspecting rendered slide images — catches overflow, overlaps, low-contrast text, and leftover placeholders

Triggers automatically when you mention "deck", "slides", "presentation", or any `.pptx` filename.

**Use when:** Creating pitch decks, editing existing presentations, or extracting content from `.pptx` files.

---

### `ai-seo`
**Optimise content to get cited by AI search engines (ChatGPT, Perplexity, Google AI Overviews).**

Covers the full strategy for appearing in AI-generated answers:

- **Audit**: Check your current AI visibility across ChatGPT, Perplexity, and Google AI Overviews; identify who is being cited instead of you
- **Structure** (Pillar 1): Rewrite content into extractable blocks — definition blocks, step-by-step blocks, comparison tables, FAQ blocks — with 40-60 word answer passages
- **Authority** (Pillar 2): Add statistics with sources (+37% citation boost), expert quotes (+30%), author attribution, and freshness signals — based on Princeton GEO research
- **Presence** (Pillar 3): Build third-party citations via Wikipedia, Reddit, industry publications, and review sites (brands are 6.5x more likely to be cited via third-party sources)
- **Schema markup**: FAQPage, HowTo, Article, Product schemas — content with proper schema shows 30-40% higher AI visibility
- **Bot access**: Ensure GPTBot, PerplexityBot, ClaudeBot, and Google-Extended are not blocked in `robots.txt`
- **Monitoring**: Tools (Otterly, Peec AI, ZipTie) and DIY monthly tracking

Key insight: Traditional SEO gets you ranked. AI SEO gets you **cited**. A well-structured page on page 2 can be cited over a poorly-structured page 1 result.

**Use when:** You want your content to appear in AI-generated answers, or a competitor is being cited and you're not.

---

### `find-skills`
**Discover and install skills from the open agent skills ecosystem.**

Helps you extend Claude Code when you need specialised capabilities:

- Searches [skills.sh](https://skills.sh/) — the package registry for agent skills
- Checks the leaderboard for popular, battle-tested skills before running a search
- Verifies quality (install count, source reputation, GitHub stars) before recommending
- Installs skills with `npx skills add <owner/repo@skill>` — globally or per-project

Key commands:
```bash
npx skills find [query]   # Search for skills
npx skills add <package>  # Install a skill
npx skills check          # Check for updates
npx skills update         # Update all skills
```

Covers categories: web development, testing, DevOps, documentation, code quality, design, and productivity.

**Use when:** You ask "is there a skill for X?" or want to browse what's available in the ecosystem.

---

## CLAUDE-template.md

A starter template for `CLAUDE.md` — the file that tells Claude Code how your project works.

Covers: project overview, tech stack, commands, folder structure, architecture, code patterns, testing, validation, key files, and on-demand context references.

Copy it to the root of any project, fill in the blanks, and Claude will understand your codebase from the first message of every session.

---

## How to Use

Copy the commands and skills you want into your project's `.claude/` folder:

```
your-project/
└── .claude/
    ├── commands/
    │   ├── commit.md
    │   └── plan-feature.md
    └── skills/
        └── agent-browser/
            └── SKILL.md
```

Then use them in Claude Code:
- Slash commands: `/commit`, `/plan-feature`, etc.
- Skills trigger automatically based on what you ask Claude to do

---

## Resources

- [Claude Code Docs](https://docs.anthropic.com/en/docs/claude-code)
- [Claude Code on GitHub](https://github.com/anthropics/claude-code)
