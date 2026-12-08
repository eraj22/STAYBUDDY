import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import '../theme.dart';

/// Shows an assistant reply with simple formatting: `### ` headings,
/// `- ` bullets, `1. ` numbered steps and `**bold**` values. Anything else is
/// shown as plain text, so older replies still look the same.
class ChatReplyText extends StatelessWidget {
  const ChatReplyText(this.text, {super.key, this.textDirection});

  final String text;
  final TextDirection? textDirection;

  static final _heading = RegExp(r'^#{1,4}\s+(.*)$');
  static final _bullet = RegExp(r'^[-*•]\s+(.*)$');
  static final _numbered = RegExp(r'^(\d{1,2})[.)]\s+(.*)$');
  static final _bold = RegExp(r'\*\*(.+?)\*\*');

  TextStyle get _body => GoogleFonts.dmSans(height: 1.5, fontSize: 13, color: Colors.white);

  List<TextSpan> _inline(String line, TextStyle base) {
    final spans = <TextSpan>[];
    var last = 0;
    for (final match in _bold.allMatches(line)) {
      if (match.start > last) spans.add(TextSpan(text: line.substring(last, match.start)));
      spans.add(TextSpan(text: match.group(1), style: base.copyWith(fontWeight: FontWeight.w800, color: AppTheme.tealMint)));
      last = match.end;
    }
    if (last < line.length) spans.add(TextSpan(text: line.substring(last)));
    return spans;
  }

  Widget _rich(String line, TextStyle style) => Text.rich(TextSpan(style: style, children: _inline(line, style)), textDirection: textDirection);

  Widget _marked(Widget marker, String line) => Padding(
    padding: const EdgeInsets.only(top: 3, bottom: 3),
    child: Row(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, textDirection: textDirection, children: [
      SizedBox(width: 22, child: Padding(padding: const EdgeInsets.only(top: 1), child: marker)),
      Flexible(child: _rich(line, _body)),
    ]),
  );

  @override
  Widget build(BuildContext context) {
    final children = <Widget>[];
    var gap = false;
    for (final raw in text.replaceAll('\r', '').split('\n')) {
      final line = raw.trim();
      if (line.isEmpty) {
        gap = true;
        continue;
      }
      if (gap && children.isNotEmpty) children.add(const SizedBox(height: 8));
      gap = false;
      final heading = _heading.firstMatch(line);
      final bullet = _bullet.firstMatch(line);
      final numbered = _numbered.firstMatch(line);
      if (heading != null) {
        if (children.isNotEmpty) children.add(const SizedBox(height: 6));
        children.add(Container(
          margin: const EdgeInsets.only(bottom: 4),
          padding: const EdgeInsets.only(bottom: 4),
          decoration: BoxDecoration(border: Border(bottom: BorderSide(color: AppTheme.tealMint.withOpacity(.25)))),
          child: _rich(heading.group(1)!.replaceAll('**', ''), GoogleFonts.dmSans(fontSize: 14, height: 1.35, fontWeight: FontWeight.w800, color: Colors.white)),
        ));
      } else if (bullet != null) {
        children.add(_marked(
          Align(alignment: AlignmentDirectional.centerStart, child: Container(margin: const EdgeInsets.only(top: 6), width: 6, height: 6, decoration: const BoxDecoration(color: AppTheme.tealMint, shape: BoxShape.circle))),
          bullet.group(1)!,
        ));
      } else if (numbered != null) {
        children.add(_marked(
          Container(
            width: 17, height: 17, alignment: Alignment.center,
            decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.18), borderRadius: BorderRadius.circular(6)),
            child: Text(numbered.group(1)!, style: GoogleFonts.dmSans(fontSize: 10, fontWeight: FontWeight.w800, color: AppTheme.tealMint)),
          ),
          numbered.group(2)!,
        ));
      } else {
        children.add(_rich(line, _body));
      }
    }
    if (children.isEmpty) return const SizedBox.shrink();
    return SelectionArea(child: Column(crossAxisAlignment: CrossAxisAlignment.start, mainAxisSize: MainAxisSize.min, children: children));
  }
}
