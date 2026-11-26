/**
 * Shown before the camera can start (spec: no monitoring without clear consent). Describes what
 * actually happens with the video in this version.
 */
export function ConsentNotice({ accepted, onChange }: { accepted: boolean; onChange: (v: boolean) => void }) {
  return (
    <section className="consent" aria-labelledby="consent-heading">
      <h2 id="consent-heading">Before you start</h2>
      <ul>
        <li>
          This session uses your webcam to detect people, mobile phones, faces, hands, body position and
          headphones or earbuds.
        </li>
        <li>
          All video analysis runs <strong>on this computer, in your browser</strong>. Video frames are not
          uploaded.
        </li>
        <li>
          An <strong>ear check</strong> asks you to turn your head right and left. The camera frames from 10
          seconds before to 10 seconds after it, and close-ups of your ears, are kept <strong>in this browser
          only</strong>, until they are downloaded or discarded. Otherwise only the last 10 seconds are held in
          memory, and nothing is saved.
        </li>
        <li>Detections are signals for a human reviewer, never an automatic verdict.</li>
        <li>You can stop the camera at any time.</li>
      </ul>
      <label className="consent-check">
        <input type="checkbox" checked={accepted} onChange={(e) => onChange(e.target.checked)} />I understand
        and agree to camera monitoring for this session.
      </label>
    </section>
  );
}
