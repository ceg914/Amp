// OpenUtau의 읽기 코드(OpenUtau.Core.Format)로 폴더의 USTX·UFData·MIDI·MusicXML을 읽어 음표와 템포를 JSON으로 적는다.
// 화면을 띄우지 않으므로 'OpenUtau에서 열어 봤다'는 확인이 아니다. 쓰는 법은 external_apps.md에 있다.
using System.Text; using System.Text.Json; using OpenUtau.Core.Format; using OpenUtau.Core.Ustx;
Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
var all = new SortedDictionary<string, object>();
foreach (var f in Directory.GetFiles(args[0]).OrderBy(x => x)) {
    var name = Path.GetFileName(f);
    var kind = name.EndsWith(".ufdata.json") ? "ufdata" : Path.GetExtension(name).TrimStart('.');
    if (!new[] { "ufdata", "ustx", "mid", "musicxml" }.Contains(kind)) continue;
    try {
        UProject p = kind switch { "ustx" => Ustx.Load(f), "mid" => MidiWriter.LoadProject(f), "ufdata" => Ufdata.Load(f), _ => MusicXML.LoadProject(f) };
        p.timeAxis.BuildSegments(p);
        all[name] = new { tempos = p.tempos.Select(t => new { t.position, t.bpm }), tracks = p.tracks.Select(t => t.TrackName),
            parts = p.parts.OfType<UVoicePart>().Select(v => new { v.name, v.trackNo, notes = v.notes.Select(n => new { on = v.position + n.position, n.duration, n.tone, n.lyric }) }) };
    } catch (Exception e) { all[name] = new { error = e.GetType().Name + ": " + e.Message }; }
}
File.WriteAllText(args[1], JsonSerializer.Serialize(all, new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
