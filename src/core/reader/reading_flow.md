# Reading Module: Core Workflow

This document outlines the step-by-step logic of the `reading` module within the assistive eyeglass system. It describes how the system processes a page image, extracts structured content, and narrates it meaningfully to the user.

---

## 📖 Reading Loop Workflow

This loop executes each time a new book page is captured or detected.

```mermaid
flowchart TD
    A[Frame Received] --> B[Update Context]
    B --> C[Detect Page Blocks]
    C --> D[Sort Blocks]
    D --> E[LLM Summarization]
    E --> F[Narrate Summary]
    F --> G[For Each Block → Narrate via Dispatcher]
    G --> H[Check Page Continuity]
    H --> I[Save Summary + Logs]
    I --> J[Wait for Page Flip]
    J --> A
```

### 1. Frame Received

* Input: Image/frame from camera module or pipeline
* Precondition: Image is correctly oriented

### 2. Page Context Update

* Module: `BookContextManager`
* Actions:

  * Update current page number
  * Save summary of previous page
  * Load or refresh current book’s metadata (subject, type, etc.)

### 3. Detect Page Components

* Module: `LayoutDetector.get_blocks(frame)`
* Output: List of page blocks (headers, paragraphs, images, tables, etc.) with:

  * `label`
  * `text`
  * `bbox`

### 4. Sort Blocks in Reading Order

* Utility: `sort_blocks_reading_order(blocks)`
* Sorts using `(y_min, x_min)` from `bbox`

### 5. LLM Page Summarization

* Module: `llm.summarize_page(blocks)`
* Output: Brief page summary
* Example: “This page introduces Newton’s laws with a diagram and a table.”

### 6. Narrate Page Summary

* Module: `tts.speak(summary)`
* Optionally prompt the user before proceeding

### 7. Block-by-Block Narration

* Loop through `sorted_blocks`
* For each block:

  * Module: `NarratorDispatcher.dispatch(block)`
  * Sub-narrators handle specifics: `NarrateHeader`, `NarrateParagraph`, etc.
  * Each narrator can:

    * Analyze structure
    * Insert tone/styling cues
    * Speak via TTS

### 8. Page Continuity Check

* Module: `PageContinuityChecker.analyze_continuity(blocks)`
* Uses LLM to infer if content continues on the next page
* Narrates cue accordingly

### 9. Save Page Memory and Logs

* Module: `MemoryManager`
* Save current summary, narration history, and optional logs

### 10. Wait for Page Turn

* Triggered by:

  * Frame change detection
  * User button tap

→ Return to Step 1

---

## Optional Supporting Threads/Services

* **TTS Queue Thread**: Prevents blocking during long narrations
* **Internet/API Monitor**: Monitors LLM or TTS API availability
* **Crash Recovery Daemon**: Saves resume state on interruption

---

## Example Block

```json
{
  "label": "paragraph",
  "text": "Newton's second law states that...",
  "bbox": [50, 130, 500, 200]
}
```

---

This workflow is the basis for the `reading` package implementation. Each step can be modularized and tested individually.
