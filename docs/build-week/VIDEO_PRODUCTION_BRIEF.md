# Video Production Brief

Do not optimize for visual flashiness. Optimize for clarity, credibility, and trust. Every scene should exist because it helps the viewer understand the system—not because it looks impressive.

## Production Goal

Produce a calm, factual demonstration of **The Scientific Method for AI** in
under three minutes. The viewer should understand the problem, the evidence
workflow, GPT-5.6's bounded role, the human decision boundary, and the platform's
domain independence without needing to read code or raw JSON.

Use [DEMO_SCRIPT.md](DEMO_SCRIPT.md) as the narration source. Target a finished
duration of 2:35 to 2:50.

## Capability Assessment

Assessment performed locally on July 20, 2026:

| Capability | Status | Production implication |
| --- | --- | --- |
| Dashboard interaction | Available through Codex's in-app browser | Codex can operate and inspect the local dashboard after explicit permission |
| Text-to-speech | Available through Windows `System.Speech` | Narration can be generated locally after voice approval |
| Voice option 1 | Microsoft Zira Desktop | Clear higher-register US English option |
| Voice option 2 | Microsoft David Desktop | Clear lower-register US English option |
| General desktop control | Not available in the current Codex session | Codex cannot currently operate arbitrary desktop applications |
| Screen recording | No supported recorder detected | User must select or provide a recorder before production begins |
| Video editing | No supported editor detected | User must select or provide an editor before production begins |
| Video encoding | No `ffmpeg` executable detected | Export depends on the chosen editor or a separately approved encoder |

Do not begin production from this brief alone. First obtain explicit permission
for dashboard operation, narration generation, recording, and editing, and
confirm the recorder and editor to use.

## Visual Direction

- Record at 1920x1080 with the browser at 100% zoom.
- Use the dashboard's existing dark navy presentation; do not add decorative
  effects that compete with the evidence.
- Keep the cursor still during narration unless it is pointing to the item being
  discussed.
- Use slow, direct cuts or short dissolves. Avoid zoom pulses, rapid pans, and
  artificial camera shake.
- Do not display terminals containing environment variables, local user paths,
  request arguments, prompts, or provider output.
- Do not display raw JSON in the main narrative. Artifact filenames may appear
  only when explaining verification.
- Treat all delivery and soccer values as synthetic demonstrations.

## Dashboard Preparation

From the repository root, generate the static dashboard:

```powershell
python -m research_lab.dashboard --output artifacts/dashboard/index.html
```

To present an accepted OpenAI result, use a verified public artifact bundle and
regenerate with `--overwrite`:

```powershell
python -m research_lab.dashboard --openai-bundle path/to/verified-bundle --output artifacts/dashboard/index.html --overwrite
```

Serve the generated directory locally:

```powershell
python -m http.server 8000 --directory artifacts/dashboard
```

Open `http://localhost:8000/`. Before recording, confirm both domain tabs work,
relative artifact links resolve, no browser console errors occur, and no private
local path is visible.

## Scene-to-Dashboard Plan

### Scene 1: Opening, 0:00-0:20

**Visual:** Full-screen title card, not the dashboard.

**Card text:**

```text
The Scientific Method for AI
An Evidence-Based Research Platform
```

Fade in over 0.6 seconds. Hold while the two opening narration paragraphs play.
No cursor.

### Scene 2: Mission, 0:20-0:35

**Visual:** Cut to the top of the Delivery Forecasting dashboard. Keep the title,
subtitle, and status summary fully visible.

**Cursor:** Park in an empty margin. Do not circle the title.

### Scene 3: The Problem, 0:35-0:55

**Visual:** Move slowly from the executive comparison toward the model-change
section. Use one deliberate scroll lasting about two seconds, then hold.

**Cursor:** Point once to the baseline/candidate comparison, then move away.

### Scene 4: Deterministic Research, 0:55-1:20

**Visual:** Show the comparison cards, shared-event evaluation, and exact
controlled change. Pause long enough for the labels to be read.

**Cursor:** Trace the evidence flow once: baseline, candidate, controlled change.
No repeated motion.

### Scene 5: GPT-5.6 as Collaborator, 1:20-1:48

**Visual:** Show deterministic and GPT-5.6 recommendation panels together. If an
accepted verified bundle is loaded, frame the selected candidates, agreement,
and trusted recommendation ID. Show the honest unavailable message for fields
that are not persisted.

**Cursor:** Point to the deterministic candidate, then the live candidate, then
the agreement badge. Pause at least 1.5 seconds on each.

### Scene 6: Integrity and Human Review, 1:48-2:08

**Visual:** Scroll through integrity checks, GPT-selected supporting evidence,
package-wide limitations, and Human Review Required.

**Cursor:** Hover over one review control to demonstrate local state, but do not
imply that the control deploys, retrains, or writes a decision.

### Scene 7: Domain Independence, 2:08-2:28

**Visual:** Click Soccer Forecasting. Hold at the top until all visible values
update, then scroll once to its evidence and limitations.

**Cursor:** One click only, followed by a two-second pause so the domain change
is unmistakable.

### Scene 8: Built with Codex, 2:28-2:42

**Visual:** Use two or three still captures: selected Research Lab modules, the
test command completing successfully, and the dashboard. Crop terminals so no
user path or environment detail is visible.

**Cursor:** None during stills.

### Scene 9: Closing, 2:42-2:50

**Visual:** Fade to the final card:

```text
The Scientific Method for AI
An Evidence-Based Research Platform
Built with Codex + GPT-5.6
Evidence Before Automation.
```

Hold for at least two seconds after narration ends.

## Narration Production

1. Record or synthesize the complete script as one clean master take.
2. For TTS, audition Microsoft Zira Desktop and Microsoft David Desktop using
   the opening two paragraphs before choosing a voice.
3. Use a measured pace near 135 to 145 words per minute.
4. Pronounce "GPT-5.6" as "G P T five point six" and "Codex" as "code-ex."
5. Leave short pauses after the mission, the safety boundary, and the final
   philosophy.
6. Export a lossless narration master before mixing it into the video.
7. Do not use an online TTS service or upload the script without explicit user
   approval.

## Recording Instructions

1. Close notifications and unrelated applications.
2. Verify the browser contains no personal bookmarks, profile menu, or private
   filesystem location in the frame.
3. Record the dashboard at 1920x1080 and 30 frames per second or higher.
4. Capture each scene separately with two seconds of still footage before and
   after the intended action.
5. Repeat a scene only when necessary; do not alter repository data to improve a
   take.
6. Do not make a live OpenAI request during recording. Use persisted verified
   public artifacts.
7. Record title and final cards as clean 1920x1080 frames.

## Editing Instructions

1. Assemble scenes in script order before adding transitions.
2. Align visual changes to the corresponding narration sentence.
3. Trim dead time while preserving readable holds on evidence and limitations.
4. Use straight cuts or dissolves no longer than 0.35 seconds.
5. Normalize narration for clear speech without aggressive compression.
6. Add captions from the final narration and manually verify technical terms.
7. Do not add background music unless it remains clearly below narration and is
   licensed for public use.
8. Do not add claims, badges, or statistics not present in verified artifacts.

## Export Settings

- Resolution: 1920x1080
- Container: MP4
- Video codec: H.264
- Frame rate: match the recording, preferably 30 fps
- Audio codec: AAC, 48 kHz
- Audio: clear stereo or mono narration with no clipping
- Duration: under 3:00
- Compatibility: standard YouTube-compatible MP4
- Suggested filename: `the-scientific-method-for-ai-build-week-demo.mp4`

## Quality-Assurance Checklist

- [ ] Final runtime is under three minutes.
- [ ] Opening narration matches the approved script.
- [ ] Final card contains all four approved lines.
- [ ] Delivery and soccer are identified as synthetic demonstrations.
- [ ] GPT-5.6 is presented as bounded analysis, not autonomous authority.
- [ ] Deterministic fallback and human review are visible.
- [ ] All evidence, metrics, statuses, and integrity claims match trusted data.
- [ ] No raw prompt, response, provider payload, credential, or private path is
  visible or audible.
- [ ] No notification, browser profile, or account detail appears.
- [ ] Captions are accurate and synchronized.
- [ ] Text is legible at normal playback size.
- [ ] There are no cursor jumps, clipped panels, scroll jolts, or console errors.
- [ ] Narration is clear, level, and free of clipping.
- [ ] The final MP4 plays from beginning to end in a standard media player.
- [ ] The exported file is 1920x1080, H.264/AAC, and under three minutes.

## Permission and Stop Boundaries

After explicit permission is granted, Codex Computer Use may operate the local
dashboard, recording software, and editing application when those capabilities
are available. Codex must stop before:

- publishing or uploading to YouTube;
- submitting or editing the live Devpost entry;
- entering credentials;
- changing account, privacy, channel, or billing settings;
- performing any irreversible action.

The user must review and approve the final export before any public upload or
submission step.
