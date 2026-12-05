import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:file_picker/file_picker.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:just_audio/just_audio.dart';
import 'package:record/record.dart';

import '../api.dart';
import '../services/chat_voice_recording_native.dart'
    if (dart.library.html) '../services/chat_voice_recording_web.dart' as web_voice;
import '../theme.dart';
import 'responsive_shell.dart';

class ChatUploadFile {
  const ChatUploadFile({required this.name, required this.bytes, required this.mimeType});

  final String name;
  final Uint8List bytes;
  final String mimeType;
}

class _EmojiCategory {
  const _EmojiCategory(this.label, this.icon, this.emojis);

  final String label;
  final IconData icon;
  final String emojis;

  List<String> get items => emojis.split(' ');
}

class ChatComposer extends StatefulWidget {
  const ChatComposer({
    super.key,
    required this.onSendText,
    required this.onSendVoice,
    required this.onSendAttachments,
    this.sending = false,
    this.hint = 'Write a message…',
    this.lightSurface = false,
  });

  final Future<void> Function(String text) onSendText;
  final Future<void> Function(String audioData, String mimeType) onSendVoice;
  final Future<void> Function(List<ChatUploadFile> files, String caption) onSendAttachments;
  final bool sending;
  final String hint;
  final bool lightSurface;

  @override
  State<ChatComposer> createState() => _ChatComposerState();
}

class _ChatComposerState extends State<ChatComposer> {
  final _text = TextEditingController();
  final _attachKey = GlobalKey();
  final _emojiKey = GlobalKey();
  final _emojiLayerLink = LayerLink();
  // 10.10: anchor for the web attachment menu (opens just above the 📎 button).
  final _attachLayerLink = LayerLink();
  OverlayEntry? _attachOverlay;
  // 10.11: in the phone view the emoji panel opens inside the composer.
  bool _inlineEmoji = false;
  final _recorder = AudioRecorder();
  final _audio = BytesBuilder(copy: false);
  StreamSubscription<Uint8List>? _subscription;
  Timer? _timer;
  int _seconds = 0;
  bool _recording = false;
  bool _starting = false;
  bool _pickingFiles = false;
  final List<ChatUploadFile> _attachments = [];
  OverlayEntry? _emojiOverlay;

  static const _attachmentChoices = <String, List<String>>{
    'Document': ['pdf', 'doc', 'docx', 'xls', 'xlsx', 'ppt', 'pptx', 'txt'],
    'Photos & videos': ['jpg', 'jpeg', 'png', 'gif', 'webp', 'mp4', 'mov', 'webm'],
    'Audio': ['mp3', 'm4a', 'aac', 'ogg', 'wav'],
  };

  static const _emojiCategories = <_EmojiCategory>[
    _EmojiCategory('Smileys', Icons.emoji_emotions_outlined,
      '😀 😃 😄 😁 😆 😅 😂 🤣 🥲 ☺️ 😊 😇 🙂 🙃 😉 😌 😍 🥰 😘 😗 😙 😚 😋 😛 😝 😜 🤪 🤨 🧐 🤓 😎 🥸 🤩 🥳 🙂‍↕️ 🙂‍↔️ 😏 😒 🙂‍↕️ 😞 😔 😟 😕 🙁 ☹️ 😣 😖 😫 😩 🥺 🥹 😢 😭 😮‍💨 😤 😠 😡 🤬 🤯 😳 🥵 🥶 😱 😨 😰 😥 😓 🤗 🤔 🫣 🤭 🫢 🫡 🤫 🫠 🤥 😶 😶‍🌫️ 🫥 😐 😑 😬 🫨 🫤 🙄 😯 😦 😧 😮 😲 🥱 😴 🤤 😪 😵 😵‍💫 🫩 🤐 🥴 🤢 🤮 🤧 😷 🤒 🤕 🤑 🤠 😈 👿 👹 👺 🤡 💩 👻 💀 ☠️ 👽 👾 🤖 🎃 😺 😸 😹 😻 😼 😽 🙀 😿 😾'),
    _EmojiCategory('People', Icons.people_outline,
      '👋 🤚 🖐️ ✋ 🖖 🫱 🫲 🫳 🫴 🫷 🫸 👌 🤌 🤏 ✌️ 🤞 🫰 🤟 🤘 🤙 👈 👉 👆 🖕 👇 ☝️ 🫵 👍 👎 ✊ 👊 🤛 🤜 👏 🙌 🫶 👐 🤲 🤝 🙏 ✍️ 💅 🤳 💪 🦾 🦿 🦵 🦶 👂 🦻 👃 🧠 🫀 🫁 🦷 🦴 👀 👁️ 👅 👄 🫦 👶 🧒 👦 👧 🧑 👱 👨 🧔 🧔‍♂️ 🧔‍♀️ 👨‍🦰 👩‍🦰 👨‍🦱 👩‍🦱 👨‍🦳 👩‍🦳 👨‍🦲 👩‍🦲 👩 👱‍♀️ 👱‍♂️ 🧓 👴 👵 🙍 🙎 🙅 🙆 💁 🙋 🧏 🙇 🤦 🤷 🧑‍⚕️ 👨‍⚕️ 👩‍⚕️ 🧑‍🎓 👨‍🎓 👩‍🎓 🧑‍🏫 👨‍🏫 👩‍🏫 🧑‍⚖️ 👨‍⚖️ 👩‍⚖️ 🧑‍🌾 👨‍🌾 👩‍🌾 🧑‍🍳 👨‍🍳 👩‍🍳 🧑‍🔧 👨‍🔧 👩‍🔧 🧑‍💼 👨‍💼 👩‍💼 🧑‍🔬 👨‍🔬 👩‍🔬 🧑‍💻 👨‍💻 👩‍💻 🧑‍🎤 👨‍🎤 👩‍🎤 🧑‍🎨 👨‍🎨 👩‍🎨 🧑‍🚒 👨‍🚒 👩‍🚒 🧑‍✈️ 👨‍✈️ 👩‍✈️ 🧑‍🚀 👨‍🚀 👩‍🚀 🧑‍🤝‍🧑 👭 👫 👬 💏 💑 👪 🧑‍🍼 👨‍🍼 👩‍🍼 🤰 🫃 🫄 🤱 👼 🎅 🤶 🧑‍🎄 🦸 🦹 🧙 🧚 🧛 🧜 🧝 🧞 🧟 💆 💇 🚶 🧍 🧎 🏃 💃 🕺 🕴️ 👯 🧖 🧗 🏇 🏂 🏌️ 🏄 🚣 🏊 ⛹️ 🏋️ 🚴 🚵 🤸 🤼 🤽 🤾 🤹 🧘 🛌'),
    _EmojiCategory('Animals & nature', Icons.pets,
      '🐶 🐱 🐭 🐹 🐰 🦊 🐻 🐼 🐻‍❄️ 🐨 🐯 🦁 🐮 🐷 🐽 🐸 🐵 🙈 🙉 🙊 🐒 🦍 🦧 🐔 🐧 🐦 🐦‍⬛ 🐤 🐣 🐥 🪿 🦆 🦅 🦉 🦇 🐺 🐗 🐴 🫎 🫏 🦄 🐝 🪱 🐛 🦋 🐌 🪲 🐞 🐜 🪰 🪳 🦟 🦗 🕷️ 🕸️ 🦂 🐢 🐍 🦎 🦖 🦕 🐙 🦑 🪼 🦐 🦞 🦀 🐡 🐠 🐟 🐬 🐳 🐋 🦈 🐊 🐅 🐆 🦓 🦍 🦣 🦛 🦏 🐪 🐫 🦒 🦘 🦬 🐃 🐂 🐄 🫏 🐎 🐖 🐏 🐑 🦙 🐐 🦌 🐕 🦮 🐕‍🦺 🐩 🐈 🐈‍⬛ 🪶 🪽 🐓 🦃 🦤 🦚 🦜 🪽 🦢 🦩 🕊️ 🐇 🦝 🦨 🦡 🦫 🦦 🦥 🐁 🐀 🐿️ 🦔 🐾 🌵 🎄 🌲 🌳 🌴 🪵 🌱 🌿 ☘️ 🍀 🎍 🪴 🎋 🍃 🍂 🍁 🪺 🪹 🍄 🌾 💐 🌷 🪷 🌹 🥀 🌺 🌸 🌼 🌻 🌞 🌝 🌛 🌜 🌚 🌕 🌖 🌗 🌘 🌑 🌒 🌓 🌔 🌙 🌎 🌍 🌏 🪐 💫 ⭐ 🌟 ✨ ⚡ ☄️ 💥 🔥 🌪️ 🌈 ☀️ 🌤️ ⛅ 🌥️ ☁️ 🌦️ 🌧️ ⛈️ 🌩️ 🌨️ ❄️ ☃️ ⛄ 🌬️ 💨 💧 💦 ☔ ☂️ 🌊'),
    _EmojiCategory('Food & drink', Icons.restaurant_outlined,
      '🍏 🍎 🍐 🍊 🍋 🍋‍🟩 🍌 🍉 🍇 🍓 🫐 🍈 🍒 🍑 🥭 🍍 🥥 🥝 🍅 🫒 🥑 🍆 🥔 🥕 🌽 🌶️ 🫑 🥒 🥬 🥦 🧄 🧅 🥜 🫘 🌰 🫚 🫛 🍄 🥐 🥯 🍞 🥖 🥨 🧀 🥚 🍳 🧈 🥞 🧇 🥓 🥩 🍗 🍖 🌭 🍔 🍟 🍕 🫓 🥪 🥙 🧆 🌮 🌯 🫔 🥗 🥘 🫕 🥫 🍝 🍜 🍲 🍛 🍣 🍱 🥟 🦪 🍤 🍙 🍚 🍘 🍥 🥠 🥮 🍢 🍡 🍧 🍨 🍦 🥧 🧁 🍰 🎂 🍮 🍭 🍬 🍫 🍿 🍩 🍪 🌰 🥛 🍼 ☕ 🫖 🍵 🧃 🥤 🧋 🫙 🍶 🍺 🍻 🥂 🍷 🥃 🍸 🍹 🧉 🍾 🧊 🥄 🍴 🍽️ 🥣 🥡 🥢 🧂'),
    _EmojiCategory('Travel & places', Icons.public,
      '🚗 🚕 🚙 🚌 🚎 🏎️ 🚓 🚑 🚒 🚐 🛻 🚚 🚛 🚜 🛵 🏍️ 🛺 🚲 🛴 🛹 🛼 🚏 🛣️ 🛤️ 🛢️ ⛽ 🛞 🚨 🚥 🚦 🛑 🚧 ⚓ 🛟 ⛵ 🛶 🚤 🛳️ ⛴️ 🛥️ 🚢 ✈️ 🛩️ 🛫 🛬 🪂 💺 🚁 🚟 🚠 🚡 🛰️ 🚀 🛸 🌍 🗺️ 🧭 🏔️ ⛰️ 🌋 🗻 🏕️ 🏖️ 🏜️ 🏝️ 🏞️ 🏟️ 🏛️ 🏗️ 🧱 🪨 🪵 🛖 🏘️ 🏚️ 🏠 🏡 🏢 🏣 🏤 🏥 🏦 🏨 🏩 🏪 🏫 🏬 🏭 🏯 🏰 💒 🗼 🗽 ⛪ 🕌 🛕 🕍 ⛩️ 🕋 ⛲ ⛺ 🌁 🌃 🏙️ 🌄 🌅 🌆 🌇 🌉 ♨️ 🎠 🛝 🎡 🎢 💈 🎪'),
    _EmojiCategory('Activities', Icons.sports_soccer,
      '⚽ 🏀 🏈 ⚾ 🥎 🎾 🏐 🏉 🥏 🎱 🪀 🏓 🏸 🏒 🏑 🥍 🏏 🏹 🥅 ⛳ 🪁 🏄 🛹 🛼 🛷 ⛸️ 🥌 🎣 🤿 🎽 🥋 🥊 🥇 🥈 🥉 🏆 🏅 🎖️ 🏵️ 🎗️ 🎫 🎟️ 🎪 🤹 🎭 🩰 🎨 🎬 🎤 🎧 🎼 🎹 🥁 🪘 🎷 🎺 🪗 🎸 🪕 🎻 🪈 🎲 ♟️ 🎯 🎳 🎮 🕹️ 🎰 🧩 🪅 🪩 🪄 🎴 🃏 🀄 🧸 🪆'),
    _EmojiCategory('Objects', Icons.lightbulb_outline,
      '👓 🕶️ 🥽 🥼 🦺 👔 👕 👖 🧣 🧤 🧥 🧦 👗 👘 🥻 🩱 🩲 🩳 👙 👚 🪭 👛 👜 👝 🛍️ 🎒 🩴 👞 👟 🥾 🥿 👠 👡 🩰 👢 👑 👒 🎩 🎓 🧢 🪖 ⛑️ 📿 💄 💍 💎 🔇 🔈 🔉 🔊 📢 📣 📯 🔔 🔕 🎼 🎵 🎶 🎙️ 🎚️ 🎛️ 🎤 🎧 📻 🎷 🪗 🎸 🎹 🎺 🎻 🪕 🥁 📱 📲 ☎️ 📞 📟 📠 🔋 🪫 🔌 💻 🖥️ 🖨️ ⌨️ 🖱️ 🖲️ 💽 💾 💿 📀 🧮 🎥 🎞️ 📽️ 🎬 📺 📷 📸 📹 📼 🔍 🔎 💡 🔦 🏮 🪔 📔 📕 📖 📗 📘 📙 📚 📓 📒 📃 📜 📄 📰 🗞️ 📑 🔖 🏷️ 💰 🪙 💴 💵 💶 💷 💸 💳 🧾 💹 ✉️ 📧 📨 📩 📤 📥 📦 📫 📪 📬 📭 📮 🗳️ ✏️ ✒️ 🖋️ 🖊️ 🖌️ 🖍️ 📝 💼 📁 📂 🗂️ 📅 📆 🗒️ 🗓️ 📇 📈 📉 📊 📋 📌 📍 📎 🖇️ 📏 📐 ✂️ 🗃️ 🗄️ 🗑️ 🔒 🔓 🔏 🔐 🔑 🗝️ 🔨 🪓 ⛏️ ⚒️ 🛠️ 🗡️ ⚔️ 🔫 🪃 🏹 🛡️ 🪚 🔧 🪛 🔩 ⚙️ 🗜️ ⚖️ 🦯 🔗 ⛓️ 🪝 🧰 🧲 🪜 ⚗️ 🧪 🧫 🧬 🔬 🔭 📡 💉 🩸 💊 🩹 🩼 🩺 🚪 🛗 🪞 🪟 🛏️ 🛋️ 🪑 🚽 🪠 🚿 🛁 🪤 🪒 🧴 🧷 🧹 🧺 🧻 🪣 🧼 🫧 🪥 🧽 🧯 🛒 🚬 ⚰️ 🪦 ⚱️ 🧿 🪬 🪧'),
    _EmojiCategory('Symbols', Icons.favorite_border_rounded,
      '❤️ 🧡 💛 💚 💙 💜 🖤 🩶 🤍 🤎 🩷 🩵 🩶 💔 ❤️‍🔥 ❤️‍🩹 💕 💞 💓 💗 💖 💘 💝 💟 ♥️ ❣️ 💌 💋 💯 💢 💥 💫 💦 💨 🕳️ 💬 👁️‍🗨️ 🗨️ 🗯️ 💭 💤 🔴 🟠 🟡 🟢 🔵 🟣 ⚫ ⚪ 🟤 🔺 🔻 🔸 🔹 🔶 🔷 🔳 🔲 ▪️ ▫️ ◾ ◽ ◼️ ◻️ 🟥 🟧 🟨 🟩 🟦 🟪 ⬛ ⬜ 🟫 🔈 🔉 🔊 🔔 🔕 📣 📢 💬 💭 🗯️ ♠️ ♥️ ♦️ ♣️ 🃏 🎴 🔇 🔕 🔆 🔅 📶 🛜 📳 📴 ♀️ ♂️ ⚧️ ✖️ ➕ ➖ ➗ 🟰 ♾️ ‼️ ⁉️ ❓ ❔ ❕ ❗ 〰️ 💱 💲 ⚕️ ♻️ ⚜️ 🔱 📛 🔰 ⭕ ✅ ☑️ ✔️ ❌ ❎ ➰ ➿ ➡️ ⬅️ ⬆️ ⬇️ ↗️ ↘️ ↙️ ↖️ ↔️ ↕️ 🔃 🔄 🔙 🔚 🔛 🔜 🔝 🛐 ⚛️ 🕉️ ✡️ ☸️ ☯️ ✝️ ☦️ ☪️ ☮️ 🕎 🔯 🪯 🆔 ⚠️ 🚸 ⛔ 🚫 🚳 🚭 🚯 🚱 🚷 📵 🔞 ☢️ ☣️ ⬆️ 🆗 🆕 🆒 🆓 🆙 🆚 🈁 🈯 🈳 🈵 🈴 🈲 🉐 🈹 🈺 🈶 🈚 🈷️ 🈸 🈂️ 🈂️ 🅰️ 🅱️ 🆎 🅾️ 🆑 🅿️ 🆘 🆖 🆗 🆙 🆚 🏧 💠 🔠 🔡 🔢 🔣 🔤 🔟 🔘 🔴 🔵 🟣 🟤 🟢 🟡 🟠 🟥 🟦 🟨 🟩 🟪 🟧 🟫 ⬜ ⬛ 🔶 🔷 🔸 🔹 🔺 🔻 💠 🔳 🔲 🏁 🚩 🎌 🏴 🏳️ 🏳️‍🌈 🏳️‍⚧️ 🏴‍☠️'),
    _EmojiCategory('Flags', Icons.flag,
      '🏁 🚩 🎌 🏴 🏳️ 🏳️‍🌈 🏳️‍⚧️ 🏴‍☠️ 🇦🇫 🇦🇱 🇩🇿 🇦🇷 🇦🇺 🇦🇹 🇧🇩 🇧🇪 🇧🇷 🇨🇦 🇨🇳 🇩🇰 🇪🇬 🇫🇮 🇫🇷 🇩🇪 🇬🇷 🇭🇰 🇮🇳 🇮🇩 🇮🇷 🇮🇶 🇮🇪 🇮🇹 🇯🇵 🇰🇪 🇰🇷 🇲🇾 🇲🇻 🇲🇽 🇳🇵 🇳🇱 🇳🇿 🇳🇬 🇳🇴 🇴🇲 🇵🇰 🇵🇸 🇵🇭 🇵🇱 🇵🇹 🇶🇦 🇷🇺 🇸🇦 🇸🇬 🇿🇦 🇪🇸 🇱🇰 🇸🇪 🇨🇭 🇹🇭 🇹🇷 🇺🇦 🇦🇪 🇬🇧 🇺🇸 🇻🇳 🇾🇪'),
  ];

  @override
  void dispose() {
    _emojiOverlay?.remove();
    _attachOverlay?.remove();
    _timer?.cancel();
    _subscription?.cancel();
    _recorder.dispose();
    _text.dispose();
    super.dispose();
  }

  Future<void> _sendText() async {
    if (_attachments.isNotEmpty) {
      if (widget.sending) return;
      try {
        await widget.onSendAttachments(List.unmodifiable(_attachments), _text.text.trim());
        if (mounted) setState(() => _attachments.clear());
        _text.clear();
      } catch (error) {
        _showError(error.toString().replaceFirst('Exception: ', ''));
      }
      return;
    }
    final value = _text.text.trim();
    if (value.isEmpty || widget.sending) return;
    _text.clear();
    await widget.onSendText(value);
  }

  Future<void> _chooseAttachments() async {
    if (_pickingFiles || widget.sending || _recording) return;
    final kind = ResponsiveShell.isWebPreview(context)
        ? await _attachMenuAboveButton()
        // In the phone view a bottom sheet always opens fully on screen.
        : await showModalBottomSheet<String>(
      context: context,
      useRootNavigator: true,
      backgroundColor: widget.lightSurface ? Colors.white : const Color(0xFF063E40),
      shape: RoundedRectangleBorder(
        borderRadius: const BorderRadius.vertical(top: Radius.circular(22)),
        side: BorderSide(color: AppTheme.tealMint.withOpacity(.24)),
      ),
      builder: (sheet) => SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(8, 10, 8, 10),
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.start, children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(12, 4, 12, 8),
              child: Text('Attach',
                  style: GoogleFonts.dmSans(
                      color: widget.lightSurface ? const Color(0xFF163F3C) : Colors.white, fontWeight: FontWeight.w800, fontSize: 15)),
            ),
            _attachmentMenuItem(sheet, 'Document', 'PDF, Word, Excel or text', Icons.description_rounded, const Color(0xFF8870F2)),
            _attachmentMenuItem(sheet, 'Photos & videos', 'Images and video clips', Icons.perm_media_rounded, const Color(0xFF1AA68D)),
            _attachmentMenuItem(sheet, 'Audio', 'MP3, M4A, AAC, OGG or WAV', Icons.headphones_rounded, const Color(0xFFE29A3D)),
          ]),
        ),
      ),
    );
    if (kind == null || !mounted) return;
    setState(() => _pickingFiles = true);
    try {
      final picked = await FilePicker.pickFiles(
        dialogTitle: 'Choose $kind',
        type: FileType.custom,
        allowedExtensions: _attachmentChoices[kind],
      );
      if (picked.isEmpty) return;
      final remaining = 5 - _attachments.length;
      if (remaining <= 0) throw Exception('You can attach up to 5 files to one message.');
      final additions = <ChatUploadFile>[];
      for (final file in picked.take(remaining)) {
        final size = file.lengthSync() ?? await file.length() ?? 0;
        if (size <= 0) continue;
        if (size > 10 * 1024 * 1024) throw Exception('${file.name} is larger than the 10 MB limit.');
        final bytes = await file.readAsBytes();
        if (bytes.isNotEmpty) {
          additions.add(ChatUploadFile(name: file.name, bytes: bytes, mimeType: _mimeType(file.extension ?? '')));
        }
      }
      if (mounted && additions.isNotEmpty) setState(() => _attachments.addAll(additions));
    } catch (error) {
      if (mounted) _showError(error.toString().replaceFirst('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _pickingFiles = false);
    }
  }

  /// Web: a small menu pinned just above the 📎 button.
  Future<String?> _attachMenuAboveButton() {
    final completer = Completer<String?>();
    void close([String? value]) {
      _attachOverlay?.remove();
      _attachOverlay = null;
      if (!completer.isCompleted) completer.complete(value);
    }

    Widget item(String title, String subtitle, IconData icon, Color color) => ListTile(
          onTap: () => close(title),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
          leading: CircleAvatar(radius: 19, backgroundColor: color.withOpacity(.14), child: Icon(icon, color: color, size: 20)),
          title: Text(title, style: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF163F3C) : Colors.white, fontWeight: FontWeight.w700, fontSize: 14)),
          subtitle: Text(subtitle, style: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF708784) : Colors.white60, fontSize: 12)),
        );

    _attachOverlay = OverlayEntry(
      builder: (_) => Stack(children: [
        Positioned.fill(child: GestureDetector(behavior: HitTestBehavior.opaque, onTap: close, child: const SizedBox.expand())),
        CompositedTransformFollower(
          link: _attachLayerLink,
          showWhenUnlinked: false,
          targetAnchor: Alignment.topLeft,
          followerAnchor: Alignment.bottomLeft,
          offset: const Offset(0, -8),
          child: Material(
            color: widget.lightSurface ? Colors.white : const Color(0xFF063E40),
            elevation: 16,
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18), side: BorderSide(color: AppTheme.tealMint.withOpacity(.24))),
            child: SizedBox(
              width: 300,
              child: Padding(
                padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 6),
                child: Column(mainAxisSize: MainAxisSize.min, children: [
                  item('Document', 'PDF, Word, Excel or text', Icons.description_rounded, const Color(0xFF8870F2)),
                  item('Photos & videos', 'Images and video clips', Icons.perm_media_rounded, const Color(0xFF1AA68D)),
                  item('Audio', 'MP3, M4A, AAC, OGG or WAV', Icons.headphones_rounded, const Color(0xFFE29A3D)),
                ]),
              ),
            ),
          ),
        ),
      ]),
    );
    Overlay.of(context).insert(_attachOverlay!);
    return completer.future;
  }

  Widget _attachmentMenuItem(BuildContext sheet, String title, String subtitle, IconData icon, Color color) => ListTile(
        onTap: () => Navigator.pop(sheet, title),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
        leading: CircleAvatar(radius: 20, backgroundColor: color.withOpacity(.14), child: Icon(icon, color: color, size: 21)),
        title: Text(title, style: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF163F3C) : Colors.white, fontWeight: FontWeight.w700, fontSize: 14)),
        subtitle: Text(subtitle, style: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF708784) : Colors.white60, fontSize: 12)),
      );

  String _mimeType(String extension) => switch (extension.toLowerCase()) {
        'pdf' => 'application/pdf',
        'doc' => 'application/msword',
        'docx' => 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'xls' => 'application/vnd.ms-excel',
        'xlsx' => 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        'ppt' => 'application/vnd.ms-powerpoint',
        'pptx' => 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
        'txt' => 'text/plain',
        'jpg' || 'jpeg' => 'image/jpeg',
        'png' => 'image/png',
        'gif' => 'image/gif',
        'webp' => 'image/webp',
        'mp4' => 'video/mp4',
        'mov' => 'video/quicktime',
        'webm' => 'video/webm',
        'mp3' => 'audio/mpeg',
        'm4a' => 'audio/mp4',
        'aac' => 'audio/aac',
        'ogg' => 'audio/ogg',
        'wav' => 'audio/wav',
        _ => 'application/octet-stream',
      };

  void _showEmojiPicker() {
    if (_emojiOverlay != null) {
      _closeEmojiPicker();
      return;
    }
    // 10.11: phone view (mobile preview and the real app) shows the panel
    // inside the composer, so it never spills outside the phone frame.
    if (!ResponsiveShell.isWebPreview(context)) {
      setState(() => _inlineEmoji = !_inlineEmoji);
      return;
    }
    final size = MediaQuery.sizeOf(context);
    if (size.width < 560) {
      showModalBottomSheet<void>(
        context: context,
        backgroundColor: Colors.transparent,
        isScrollControlled: true,
        builder: (sheetContext) => SafeArea(
          child: SizedBox(
            height: size.height < 600 ? size.height * .72 : 430,
            child: _EmojiPickerPanel(
              categories: _emojiCategories,
              lightSurface: widget.lightSurface,
              onSelected: (emoji) {
                _insertEmoji(emoji);
                Navigator.pop(sheetContext);
              },
              onClose: () => Navigator.pop(sheetContext),
            ),
          ),
        ),
      );
      return;
    }

    _emojiOverlay = OverlayEntry(
      builder: (overlayContext) => Stack(children: [
        Positioned.fill(
          child: GestureDetector(
            behavior: HitTestBehavior.opaque,
            onTap: _closeEmojiPicker,
            child: const SizedBox.expand(),
          ),
        ),
        CompositedTransformFollower(
          link: _emojiLayerLink,
          showWhenUnlinked: false,
          targetAnchor: Alignment.topRight,
          followerAnchor: Alignment.bottomRight,
          offset: const Offset(0, -10),
          child: Material(
            color: Colors.transparent,
            elevation: 18,
            borderRadius: BorderRadius.circular(20),
            child: SizedBox(
              width: 420,
              height: 390,
              child: _EmojiPickerPanel(
                categories: _emojiCategories,
                lightSurface: widget.lightSurface,
                onSelected: (emoji) {
                  _insertEmoji(emoji);
                  _closeEmojiPicker();
                },
                onClose: _closeEmojiPicker,
              ),
            ),
          ),
        ),
      ]),
    );
    Overlay.of(context).insert(_emojiOverlay!);
  }

  void _closeEmojiPicker() {
    _emojiOverlay?.remove();
    _emojiOverlay = null;
  }

  void _insertEmoji(String emoji) {
    final value = _text.value;
    final start = value.selection.isValid ? value.selection.start : value.text.length;
    final end = value.selection.isValid ? value.selection.end : start;
    final text = value.text.replaceRange(start, end, emoji);
    _text.value = TextEditingValue(text: text, selection: TextSelection.collapsed(offset: start + emoji.length));
  }

  void _removeAttachment(int index) => setState(() => _attachments.removeAt(index));

  Future<void> _toggleRecording() async {
    if (_starting || widget.sending) return;
    if (_recording) {
      await _finishRecording();
      return;
    }
    setState(() => _starting = true);
    try {
      if (!await _recorder.hasPermission()) {
        throw Exception('Allow microphone access to record a voice message.');
      }
      _audio.clear();
      final config = RecordConfig(
        encoder: kIsWeb ? AudioEncoder.opus : AudioEncoder.aacLc,
        bitRate: 48000,
        sampleRate: 24000,
        numChannels: 1,
        echoCancel: true,
        noiseSuppress: true,
      );
      if (kIsWeb) {
        // The browser recorder returns a WebM blob URL when stopped; its
        // streaming API only supports PCM, which the messaging API cannot play.
        await _recorder.start(config, path: 'voice-message.webm');
      } else {
        final stream = await _recorder.startStream(config);
        _subscription = stream.listen(_audio.add, onError: (Object error) {
          if (mounted) _showError(error.toString());
        });
      }
      setState(() {
        _recording = true;
        _seconds = 0;
        _starting = false;
      });
      _timer = Timer.periodic(const Duration(seconds: 1), (timer) {
        if (!mounted) return;
        setState(() => _seconds++);
        if (_seconds >= 60) _finishRecording();
      });
    } catch (error) {
      if (mounted) {
        setState(() => _starting = false);
        _showError(error.toString().replaceFirst('Exception: ', ''));
      }
    }
  }

  Future<void> _finishRecording() async {
    _timer?.cancel();
    _timer = null;
    try {
      final recordingPath = await _recorder.stop();
      await _subscription?.cancel();
      _subscription = null;
      final bytes = kIsWeb
          ? await web_voice.readVoiceRecordingBytes(recordingPath)
          : _audio.takeBytes();
      if (mounted) setState(() => _recording = false);
      if (bytes.isEmpty) {
        _showError('No audio was captured. Please try again.');
        return;
      }
      if (bytes.length > 6 * 1024 * 1024) {
        _showError('That recording is too large to send. Try a shorter clip.');
        return;
      }
      final mime = kIsWeb ? 'audio/webm' : 'audio/mp4';
      await widget.onSendVoice(base64Encode(bytes), mime);
    } catch (error) {
      if (mounted) {
        setState(() => _recording = false);
        _showError(error.toString().replaceFirst('Exception: ', ''));
      }
    }
  }

  void _showError(String message) {
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(
      content: Text(message),
      behavior: SnackBarBehavior.floating,
      backgroundColor: const Color(0xFF073F40),
    ));
  }

  String get _elapsed => '0:${_seconds.toString().padLeft(2, '0')}';

  @override
  Widget build(BuildContext context) => Container(
        padding: const EdgeInsets.fromLTRB(14, 10, 14, 12),
        decoration: BoxDecoration(
          color: widget.lightSurface ? const Color(0xFFF1F7F5) : const Color(0xE9002020),
          border: Border(top: BorderSide(color: widget.lightSurface ? const Color(0xFFE2EBE8) : AppTheme.tealMint.withOpacity(.12))),
        ),
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          if (_attachments.isNotEmpty) ...[
            Align(
              alignment: Alignment.centerLeft,
              child: Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: Wrap(spacing: 7, runSpacing: 7, children: List.generate(_attachments.length, (index) {
                  final file = _attachments[index];
                  return Container(
                    constraints: const BoxConstraints(maxWidth: 220),
                    padding: const EdgeInsets.fromLTRB(9, 6, 4, 6),
                    decoration: BoxDecoration(
                      color: widget.lightSurface ? const Color(0xFFE5F3EF) : const Color(0xFF0B4A47),
                      borderRadius: BorderRadius.circular(13),
                    ),
                    child: Row(mainAxisSize: MainAxisSize.min, children: [
                      Icon(_fileIcon(file.mimeType), size: 16, color: AppTheme.tealMint),
                      const SizedBox(width: 6),
                      Flexible(child: Text(file.name, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF163F3C) : Colors.white, fontSize: 10, fontWeight: FontWeight.w600))),
                      IconButton(tooltip: 'Remove attachment', onPressed: () => _removeAttachment(index), padding: EdgeInsets.zero, constraints: const BoxConstraints.tightFor(width: 26, height: 26), icon: Icon(Icons.close_rounded, size: 15, color: widget.lightSurface ? const Color(0xFF708784) : Colors.white70)),
                    ]),
                  );
                })),
              ),
            ),
          ],
          if (_inlineEmoji)
            Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: SizedBox(
                height: 290,
                child: _EmojiPickerPanel(
                  categories: _emojiCategories,
                  lightSurface: widget.lightSurface,
                  onSelected: _insertEmoji,
                  onClose: () => setState(() => _inlineEmoji = false),
                ),
              ),
            ),
          Row(crossAxisAlignment: CrossAxisAlignment.end, children: [
            if (!_recording)
              CompositedTransformTarget(
                link: _attachLayerLink,
                child: IconButton(
                key: _attachKey,
                tooltip: 'Attach a file',
                onPressed: widget.sending || _pickingFiles ? null : _chooseAttachments,
                style: IconButton.styleFrom(
                  backgroundColor: widget.lightSurface ? const Color(0xFFE1F1EC) : const Color(0x222DBE9A),
                  foregroundColor: AppTheme.tealMint,
                  minimumSize: const Size(42, 44),
                ),
                icon: _pickingFiles
                    ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: AppTheme.tealMint))
                    : const Icon(Icons.attach_file_rounded),
              )),
            if (!_recording) const SizedBox(width: 5),
            if (_recording)
              Expanded(
                child: Container(
                  height: 48,
                  padding: const EdgeInsets.symmetric(horizontal: 14),
                  decoration: BoxDecoration(
                    color: widget.lightSurface ? const Color(0xFFFFE9E8) : const Color(0x332B1111),
                    borderRadius: BorderRadius.circular(18),
                    border: Border.all(color: const Color(0x66FF6B6B)),
                  ),
                  child: Row(children: [
                    const Icon(Icons.fiber_manual_record_rounded, color: Color(0xFFFF7777), size: 14),
                    const SizedBox(width: 9),
                    Text('Recording  $_elapsed', style: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF82373A) : Colors.white, fontSize: 12, fontWeight: FontWeight.w700)),
                    const Spacer(),
                    Text('Tap stop to send', style: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF987577) : Colors.white54, fontSize: 10)),
                  ]),
                ),
              )
            else
              Expanded(
                child: TextField(
                  controller: _text,
                  minLines: 1,
                  maxLines: 4,
                  textCapitalization: TextCapitalization.sentences,
                  onSubmitted: (_) => _sendText(),
                  style: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF163F3C) : Colors.white, fontSize: 13),
                  decoration: InputDecoration(
                    hintText: widget.hint,
                    hintStyle: GoogleFonts.dmSans(color: widget.lightSurface ? const Color(0xFF91A29F) : Colors.white54, fontSize: 12),
                    filled: true,
                    fillColor: widget.lightSurface ? Colors.white : const Color(0xB0001717),
                    contentPadding: const EdgeInsets.symmetric(horizontal: 15, vertical: 12),
                    border: OutlineInputBorder(borderRadius: BorderRadius.circular(20), borderSide: BorderSide(color: (widget.lightSurface ? const Color(0xFFDCE9E5) : Colors.white).withOpacity(widget.lightSurface ? 1 : .1))),
                    enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(20), borderSide: BorderSide(color: (widget.lightSurface ? const Color(0xFFDCE9E5) : Colors.white).withOpacity(widget.lightSurface ? 1 : .1))),
                    focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(20), borderSide: const BorderSide(color: AppTheme.tealMint)),
                  ),
                ),
              ),
            if (!_recording) ...[
              const SizedBox(width: 2),
              CompositedTransformTarget(
                link: _emojiLayerLink,
                child: IconButton(key: _emojiKey, tooltip: 'Add emoji', onPressed: _showEmojiPicker, style: IconButton.styleFrom(foregroundColor: widget.lightSurface ? const Color(0xFF668782) : Colors.white70, minimumSize: const Size(38, 44)), icon: const Icon(Icons.emoji_emotions_outlined)),
              ),
            ],
            const SizedBox(width: 2),
            IconButton(
              tooltip: _recording ? 'Stop and send voice message' : 'Record voice message',
              onPressed: widget.sending || _starting ? null : _toggleRecording,
              style: IconButton.styleFrom(
                backgroundColor: _recording ? const Color(0xFFB83B45) : (widget.lightSurface ? const Color(0xFFE1F1EC) : const Color(0x222DBE9A)),
                foregroundColor: _recording ? Colors.white : AppTheme.tealMint,
                minimumSize: const Size(42, 44),
              ),
              icon: _starting
                  ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: AppTheme.tealMint))
                  : Icon(_recording ? Icons.stop_rounded : Icons.mic_rounded),
            ),
            const SizedBox(width: 3),
            IconButton.filled(
              onPressed: widget.sending || _recording ? null : _sendText,
              style: IconButton.styleFrom(backgroundColor: AppTheme.teal, foregroundColor: Colors.white, minimumSize: const Size(46, 46)),
              icon: widget.sending
                  ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
                  : const Icon(Icons.send_rounded),
            ),
          ]),
        ]),
      );
}

IconData _fileIcon(String mimeType) {
  if (mimeType.startsWith('image/')) return Icons.image_rounded;
  if (mimeType.startsWith('video/')) return Icons.video_file_rounded;
  if (mimeType.startsWith('audio/')) return Icons.audio_file_rounded;
  return Icons.description_rounded;
}

class _EmojiPickerPanel extends StatefulWidget {
  const _EmojiPickerPanel({
    required this.categories,
    required this.lightSurface,
    required this.onSelected,
    required this.onClose,
  });

  final List<_EmojiCategory> categories;
  final bool lightSurface;
  final ValueChanged<String> onSelected;
  final VoidCallback onClose;

  @override
  State<_EmojiPickerPanel> createState() => _EmojiPickerPanelState();
}

class _EmojiPickerPanelState extends State<_EmojiPickerPanel> {
  int _selectedCategory = 0;

  @override
  Widget build(BuildContext context) {
    final foreground = widget.lightSurface ? const Color(0xFF163F3C) : Colors.white;
    final muted = widget.lightSurface ? const Color(0xFF718783) : Colors.white60;
    final surface = widget.lightSurface ? const Color(0xFFF9FCFB) : const Color(0xFF063E40);
    const active = Color(0xFF0C9484);

    return Container(
      decoration: BoxDecoration(
        color: surface,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: AppTheme.tealMint.withOpacity(.28)),
        boxShadow: [
          BoxShadow(color: Colors.black.withOpacity(.22), blurRadius: 26, offset: const Offset(0, 10)),
        ],
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(14, 10, 8, 5),
          child: Row(children: [
            Expanded(
              child: Text(
                widget.categories[_selectedCategory].label,
                style: GoogleFonts.dmSans(color: foreground, fontSize: 13, fontWeight: FontWeight.w800),
              ),
            ),
            IconButton(
              tooltip: 'Close emoji picker',
              onPressed: widget.onClose,
              visualDensity: VisualDensity.compact,
              icon: Icon(Icons.close_rounded, size: 18, color: muted),
            ),
          ]),
        ),
        SizedBox(
          height: 44,
          child: ListView.separated(
            padding: const EdgeInsets.symmetric(horizontal: 10),
            scrollDirection: Axis.horizontal,
            itemCount: widget.categories.length,
            separatorBuilder: (_, __) => const SizedBox(width: 4),
            itemBuilder: (context, index) {
              final category = widget.categories[index];
              final selected = index == _selectedCategory;
              return Tooltip(
                message: category.label,
                child: InkWell(
                  borderRadius: BorderRadius.circular(11),
                  onTap: () => setState(() => _selectedCategory = index),
                  child: AnimatedContainer(
                    duration: const Duration(milliseconds: 140),
                    width: 38,
                    height: 38,
                    decoration: BoxDecoration(
                      color: selected ? active.withOpacity(.14) : Colors.transparent,
                      borderRadius: BorderRadius.circular(11),
                      border: selected ? Border.all(color: active.withOpacity(.3)) : null,
                    ),
                    child: Icon(category.icon, size: 19, color: selected ? active : muted),
                  ),
                ),
              );
            },
          ),
        ),
        Divider(height: 1, color: foreground.withOpacity(.08)),
        Expanded(
          child: LayoutBuilder(builder: (context, constraints) {
            final columns = (constraints.maxWidth / 44).floor().clamp(5, 9).toInt();
            final emojis = widget.categories[_selectedCategory].items;
            return GridView.builder(
              padding: const EdgeInsets.fromLTRB(10, 8, 10, 10),
              gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                crossAxisCount: columns,
                mainAxisSpacing: 2,
                crossAxisSpacing: 2,
              ),
              itemCount: emojis.length,
              itemBuilder: (context, index) => InkWell(
                borderRadius: BorderRadius.circular(10),
                onTap: () => widget.onSelected(emojis[index]),
                child: Center(child: Text(emojis[index], style: const TextStyle(fontSize: 24))),
              ),
            );
          }),
        ),
      ]),
    );
  }
}

class ChatAttachmentView extends StatefulWidget {
  const ChatAttachmentView({
    super.key,
    required this.attachment,
    required this.hostelChat,
    this.darkSurface = false,
  });

  final Map<String, dynamic> attachment;
  final bool hostelChat;
  final bool darkSurface;

  @override
  State<ChatAttachmentView> createState() => _ChatAttachmentViewState();
}

class _ChatAttachmentViewState extends State<ChatAttachmentView> {
  Future<Uint8List>? _preview;
  bool _downloading = false;

  String get _mime => '${widget.attachment['content_type'] ?? ''}';
  bool get _isImage => _mime.startsWith('image/');
  int? get _id => int.tryParse('${widget.attachment['id'] ?? ''}');

  @override
  void initState() {
    super.initState();
    if (_isImage && _id != null) {
      _preview = Api().downloadMessageAttachment(_id!, hostelChat: widget.hostelChat);
    }
  }

  @override
  void didUpdateWidget(covariant ChatAttachmentView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.attachment['id'] != widget.attachment['id'] || oldWidget.hostelChat != widget.hostelChat) {
      _preview = _isImage && _id != null
          ? Api().downloadMessageAttachment(_id!, hostelChat: widget.hostelChat)
          : null;
    }
  }

  Future<void> _download() async {
    if (_downloading || _id == null) return;
    setState(() => _downloading = true);
    try {
      final bytes = await Api().downloadMessageAttachment(_id!, hostelChat: widget.hostelChat);
      final saved = await FilePicker.saveFile(
        fileName: '${widget.attachment['original_filename'] ?? 'attachment'}',
        bytes: bytes,
        mimeType: _mime.isEmpty ? 'application/octet-stream' : _mime,
        dialogTitle: 'Save attachment',
      );
      if (mounted && saved != null) {
        ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Attachment saved.')));
      }
    } catch (error) {
      if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))));
    } finally {
      if (mounted) setState(() => _downloading = false);
    }
  }

  void _showImage(Uint8List bytes) {
    showDialog<void>(
      context: context,
      builder: (dialogContext) => Dialog(
        backgroundColor: Colors.transparent,
        insetPadding: const EdgeInsets.all(20),
        child: Stack(alignment: Alignment.topRight, children: [
          ClipRRect(borderRadius: BorderRadius.circular(18), child: InteractiveViewer(child: Image.memory(bytes, fit: BoxFit.contain))),
          IconButton.filledTonal(onPressed: () => Navigator.pop(dialogContext), icon: const Icon(Icons.close_rounded)),
        ]),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final name = '${widget.attachment['original_filename'] ?? 'Attachment'}';
    final size = int.tryParse('${widget.attachment['byte_size'] ?? ''}') ?? 0;
    final foreground = widget.darkSurface ? Colors.white : const Color(0xFF173F3C);
    final secondary = widget.darkSurface ? Colors.white60 : const Color(0xFF708784);
    if (_isImage && _preview != null) {
      return FutureBuilder<Uint8List>(
        future: _preview,
        builder: (context, snapshot) {
          if (snapshot.hasData) {
            return Padding(
              padding: const EdgeInsets.only(top: 7),
              child: InkWell(
                onTap: () => _showImage(snapshot.data!),
                borderRadius: BorderRadius.circular(13),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(13),
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 260, maxHeight: 210),
                    child: Image.memory(snapshot.data!, fit: BoxFit.cover),
                  ),
                ),
              ),
            );
          }
          if (snapshot.hasError) return _fileRow(name, size, foreground, secondary);
          return const Padding(padding: EdgeInsets.all(10), child: SizedBox(width: 22, height: 22, child: CircularProgressIndicator(strokeWidth: 2)));
        },
      );
    }
    return _fileRow(name, size, foreground, secondary);
  }

  Widget _fileRow(String name, int size, Color foreground, Color secondary) => Container(
        margin: const EdgeInsets.only(top: 7),
        padding: const EdgeInsets.fromLTRB(10, 7, 4, 7),
        decoration: BoxDecoration(
          color: widget.darkSurface ? const Color(0x22000000) : const Color(0xFFE6F2EF),
          borderRadius: BorderRadius.circular(12),
        ),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          Icon(_fileIcon(_mime), color: AppTheme.tealMint, size: 20),
          const SizedBox(width: 8),
          Flexible(child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(name, maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: foreground, fontSize: 10, fontWeight: FontWeight.w700)),
            Text(size < 1024 * 1024 ? '${(size / 1024).ceil()} KB' : '${(size / (1024 * 1024)).toStringAsFixed(1)} MB', style: GoogleFonts.dmSans(color: secondary, fontSize: 9)),
          ])),
          IconButton(
            tooltip: 'Download $name',
            onPressed: _downloading ? null : _download,
            icon: _downloading
                ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2))
                : Icon(Icons.download_rounded, color: widget.darkSurface ? AppTheme.tealMint : AppTheme.teal, size: 20),
            visualDensity: VisualDensity.compact,
          ),
        ]),
      );
}

class VoiceMessageBubble extends StatefulWidget {
  const VoiceMessageBubble({super.key, required this.audioData, required this.mimeType, this.darkSurface = false});
  final String audioData;
  final String mimeType;
  final bool darkSurface;

  @override
  State<VoiceMessageBubble> createState() => _VoiceMessageBubbleState();
}

class _VoiceMessageBubbleState extends State<VoiceMessageBubble> {
  final _player = AudioPlayer();
  bool _ready = false;

  @override
  void initState() {
    super.initState();
    _prepare();
  }

  Future<void> _prepare() async {
    try {
      final bytes = base64Decode(widget.audioData);
      await _player.setAudioSource(AudioSource.uri(Uri.dataFromBytes(bytes, mimeType: widget.mimeType)));
      if (mounted) setState(() => _ready = true);
    } catch (_) {
      if (mounted) setState(() => _ready = false);
    }
  }

  @override
  void dispose() {
    _player.dispose();
    super.dispose();
  }

  String _duration(Duration? duration) {
    if (duration == null) return '0:00';
    final seconds = duration.inSeconds;
    return '${seconds ~/ 60}:${(seconds % 60).toString().padLeft(2, '0')}';
  }

  @override
  Widget build(BuildContext context) => SizedBox(
        width: 230,
        child: Row(children: [
          StreamBuilder<PlayerState>(
            stream: _player.playerStateStream,
            builder: (context, snapshot) => IconButton.filled(
              tooltip: _ready ? 'Play voice message' : 'Loading voice message',
              onPressed: !_ready ? null : () => snapshot.data?.playing == true ? _player.pause() : _player.play(),
              style: IconButton.styleFrom(backgroundColor: widget.darkSurface ? const Color(0xFFE5F3EF) : Colors.white.withOpacity(.13), foregroundColor: widget.darkSurface ? const Color(0xFF08766E) : Colors.white, minimumSize: const Size(38, 38)),
              icon: Icon(snapshot.data?.playing == true ? Icons.pause_rounded : Icons.play_arrow_rounded, size: 21),
            ),
          ),
          const SizedBox(width: 5),
          Expanded(child: Column(mainAxisSize: MainAxisSize.min, children: [
            StreamBuilder<Duration>(
              stream: _player.positionStream,
              builder: (_, position) => StreamBuilder<Duration?>(
                stream: _player.durationStream,
                builder: (_, duration) {
                  final total = duration.data ?? Duration.zero;
                  final progress = total.inMilliseconds == 0 ? 0.0 : (position.data?.inMilliseconds ?? 0) / total.inMilliseconds;
                  return Row(children: List.generate(24, (index) {
                    final height = 5 + ((index * 7 + 3) % 13).toDouble();
                    final base = widget.darkSurface ? const Color(0xFF148A7C) : Colors.white;
                    return Expanded(child: Padding(padding: const EdgeInsets.symmetric(horizontal: 1), child: Align(alignment: Alignment.center, child: Container(height: height, decoration: BoxDecoration(color: index / 24 < progress ? base : base.withOpacity(.34), borderRadius: BorderRadius.circular(4))))));
                  }));
                },
              ),
            ),
            const SizedBox(height: 3),
            Align(alignment: Alignment.centerLeft, child: StreamBuilder<Duration?>(stream: _player.durationStream, builder: (_, snapshot) => Text(_ready ? _duration(snapshot.data) : 'Voice message', style: GoogleFonts.dmSans(color: widget.darkSurface ? const Color(0xFF708784) : Colors.white60, fontSize: 9)))),
          ])),
        ]),
      );
}
