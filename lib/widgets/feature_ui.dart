// Shared building blocks for the feature screens added to complete the
// StayBuddy use cases (student discovery, warden tools, parent tools).
// They reproduce the original app's look: the moving teal video background,
// a white back-arrow title row, a centred column and dark translucent "glass"
// cards with mint accents (see e.g. StudentPenaltiesScreen / hostel hub).

import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../theme.dart';
import 'responsive_shell.dart';
import 'video_background.dart';
import 'web_centered.dart';

/// Colours used by the original dark screens.
class FX {
  FX._();
  static const text = Colors.white;
  static const sub = Color(0xFFB7D8D4);
  static const muted = Color(0x99FFFFFF);
  static const card = Color(0xE603383A);
  static const cardAlt = Color(0xB0003030);
  static const border = Color(0x668AD7BF);
  static const surface = Color(0x44001C1B);
  static const sheet = Color(0xFF063B3D);
  static const accent = AppTheme.tealMint;
  static const button = AppTheme.tealLight;
  static const ok = Color(0xFF5DD39E);
  static const warn = Color(0xFFFFCA70);
  static const danger = Color(0xFFFF7B7B);
  static const info = Color(0xFF85D9FF);
  static const purple = Color(0xFFC3A6FF);
  static const orange = Color(0xFFFFA36C);
  static const okTint = Color(0x2E5DD39E);
  static const warnTint = Color(0x2EFFCA70);
  static const dangerTint = Color(0x33FF7B7B);
}

/// Opens a bottom sheet in the dark feature style. A sheet opened from a
/// screen's State `context` sits above that screen's dark [Theme], so a plain
/// `showModalBottomSheet` would draw dark (unreadable) text on the dark sheet.
Future<T?> showFeatureSheet<T>({
  required BuildContext context,
  required WidgetBuilder builder,
  Color? backgroundColor,
  bool isScrollControlled = false,
  ShapeBorder? shape,
  bool? showDragHandle,
  bool useSafeArea = false,
}) {
  return showModalBottomSheet<T>(
    context: context,
    backgroundColor: backgroundColor ?? FX.sheet,
    isScrollControlled: isScrollControlled,
    shape: shape,
    showDragHandle: showDragHandle,
    useSafeArea: useSafeArea,
    builder: (ctx) => Theme(
      data: featureTheme(ctx),
      child: DefaultTextStyle.merge(style: const TextStyle(color: Colors.white), child: Builder(builder: builder)),
    ),
  );
}

/// Dark theme applied inside every feature screen so Material widgets
/// (inputs, chips, dialogs, sheets, menus, pickers) match the original look.
ThemeData featureTheme(BuildContext context) {
  final base = ThemeData(
    useMaterial3: true,
    brightness: Brightness.dark,
    colorScheme: const ColorScheme.dark(
      primary: FX.accent,
      onPrimary: Color(0xFF00302E),
      secondary: FX.accent,
      surface: FX.sheet,
      onSurface: Colors.white,
      error: FX.danger,
    ),
  );
  final border = OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: const BorderSide(color: Color(0x33FFFFFF)));
  return base.copyWith(
    scaffoldBackgroundColor: Colors.transparent,
    textTheme: GoogleFonts.dmSansTextTheme(base.textTheme).apply(bodyColor: Colors.white, displayColor: Colors.white),
    iconTheme: const IconThemeData(color: FX.accent),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: FX.surface,
      hintStyle: GoogleFonts.dmSans(color: Colors.white54, fontSize: 13),
      labelStyle: GoogleFonts.dmSans(color: FX.sub, fontSize: 13),
      prefixIconColor: FX.accent,
      suffixIconColor: FX.accent,
      border: border,
      enabledBorder: border,
      focusedBorder: border.copyWith(borderSide: const BorderSide(color: FX.accent, width: 1.3)),
    ),
    chipTheme: base.chipTheme.copyWith(
      backgroundColor: FX.cardAlt,
      selectedColor: FX.button,
      labelStyle: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w600),
      side: const BorderSide(color: Color(0xFF2D6966)),
      checkmarkColor: Colors.white,
      iconTheme: const IconThemeData(color: FX.accent, size: 16),
    ),
    dialogTheme: const DialogThemeData(backgroundColor: FX.sheet, surfaceTintColor: Colors.transparent),
    bottomSheetTheme: const BottomSheetThemeData(backgroundColor: FX.sheet, surfaceTintColor: Colors.transparent),
    popupMenuTheme: const PopupMenuThemeData(color: FX.sheet, surfaceTintColor: Colors.transparent),
    snackBarTheme: const SnackBarThemeData(backgroundColor: AppTheme.tealDark, contentTextStyle: TextStyle(color: Colors.white)),
    textButtonTheme: TextButtonThemeData(style: TextButton.styleFrom(foregroundColor: FX.accent)),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(foregroundColor: Colors.white, side: const BorderSide(color: FX.border)),
    ),
    filledButtonTheme: FilledButtonThemeData(style: FilledButton.styleFrom(backgroundColor: FX.button, foregroundColor: Colors.white)),
    listTileTheme: const ListTileThemeData(textColor: Colors.white, iconColor: FX.accent, subtitleTextStyle: TextStyle(color: FX.sub, fontSize: 13)),
    dividerTheme: const DividerThemeData(color: Color(0x33FFFFFF)),
    tabBarTheme: const TabBarThemeData(labelColor: FX.accent, unselectedLabelColor: FX.sub, indicatorColor: FX.accent, dividerColor: Colors.transparent),
    progressIndicatorTheme: const ProgressIndicatorThemeData(color: FX.accent),
    switchTheme: SwitchThemeData(
      thumbColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? Colors.white : FX.sub),
      trackColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? FX.button : FX.surface),
    ),
    checkboxTheme: CheckboxThemeData(
      fillColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? FX.button : Colors.transparent),
      side: const BorderSide(color: FX.sub),
    ),
    segmentedButtonTheme: SegmentedButtonThemeData(
      style: ButtonStyle(
        foregroundColor: const WidgetStatePropertyAll(Colors.white),
        backgroundColor: WidgetStateProperty.resolveWith((s) => s.contains(WidgetState.selected) ? FX.button : FX.surface),
        side: const WidgetStatePropertyAll(BorderSide(color: FX.border)),
      ),
    ),
  );
}

String errorText(Object error) => error.toString().replaceFirst('Exception: ', '');

void showSnack(BuildContext context, String message, {bool error = false}) {
  ScaffoldMessenger.of(context).showSnackBar(
    SnackBar(
      content: Text(message, style: const TextStyle(color: Colors.white)),
      backgroundColor: error ? const Color(0xFFB3261E) : AppTheme.tealDark,
      behavior: SnackBarBehavior.floating,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
    ),
  );
}

/// Runs [action] and shows a snackbar with [success] or the error message.
Future<bool> runAction(BuildContext context, Future<void> Function() action, {String? success}) async {
  try {
    await action();
    if (context.mounted && success != null) showSnack(context, success);
    return true;
  } catch (e) {
    if (context.mounted) showSnack(context, errorText(e), error: true);
    return false;
  }
}

String fmtDate(dynamic value, {bool time = false}) {
  if (value == null) return '—';
  final parsed = value is DateTime ? value : DateTime.tryParse(value.toString());
  if (parsed == null) return value.toString();
  final d = parsed.toLocal();
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  final base = '${d.day} ${months[d.month - 1]} ${d.year}';
  if (!time) return base;
  final hh = d.hour.toString().padLeft(2, '0');
  final mm = d.minute.toString().padLeft(2, '0');
  return '$base, $hh:$mm';
}

String titleCase(dynamic value) {
  final text = (value ?? '').toString().replaceAll('_', ' ').trim();
  if (text.isEmpty) return '—';
  // Round 19: role words are shown as Resident / Guardian.
  const roleWords = {'student': 'resident', 'students': 'residents', 'parent': 'guardian', 'parents': 'guardians'};
  return text.split(' ').map((w) => roleWords[w.toLowerCase()] ?? w).map((w) => w.isEmpty ? w : '${w[0].toUpperCase()}${w.substring(1)}').join(' ');
}

int? asInt(dynamic v) => v == null ? null : (v is int ? v : int.tryParse(v.toString()) ?? double.tryParse(v.toString())?.toInt());
double? asDouble(dynamic v) => v == null ? null : (v is num ? v.toDouble() : double.tryParse(v.toString()));

Color statusColor(String? status) {
  switch ((status ?? '').toLowerCase()) {
    case 'approved':
    case 'passed':
    case 'accepted':
    case 'resolved':
    case 'completed':
    case 'confirmed':
    case 'present':
    case 'safe':
    case 'in_hostel':
      return FX.ok;
    case 'rejected':
    case 'failed':
    case 'active':
    case 'escalated':
    case 'critical':
    case 'high':
    case 'urgent':
    case 'absent':
    case 'overdue':
    case 'not_returned':
      return FX.danger;
    case 'submitted':
    case 'open':
    case 'pending':
    case 'in_progress':
    case 'acknowledged':
    case 'medium':
    case 'late':
    case 'returned_late':
    case 'more_information_requested':
      return FX.warn;
    case 'inspection_scheduled':
    case 'conditionally_approved':
    case 'provisional':
      return FX.info;
    default:
      return FX.accent;
  }
}

class StatusChip extends StatelessWidget {
  final String label;
  final Color? color;
  const StatusChip(this.label, {super.key, this.color});

  @override
  Widget build(BuildContext context) {
    final c = color ?? statusColor(label);
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(color: c.withValues(alpha: 0.14), borderRadius: BorderRadius.circular(20)),
      child: Text(titleCase(label), style: GoogleFonts.dmSans(fontSize: 11, fontWeight: FontWeight.w800, color: c)),
    );
  }
}

/// Dark translucent card, like the original hub/penalty cards.
class FeatureCard extends StatelessWidget {
  final Widget child;
  final EdgeInsets padding;
  final VoidCallback? onTap;
  final Color? color;
  const FeatureCard({super.key, required this.child, this.padding = const EdgeInsets.all(14), this.onTap, this.color});

  @override
  Widget build(BuildContext context) {
    return Container(
      margin: const EdgeInsets.only(bottom: 10),
      decoration: BoxDecoration(
        color: color ?? FX.card,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xFF2D6966)),
      ),
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          borderRadius: BorderRadius.circular(18),
          onTap: onTap,
          child: Padding(padding: padding, child: child),
        ),
      ),
    );
  }
}

class SectionTitle extends StatelessWidget {
  final String text;
  final Widget? trailing;
  const SectionTitle(this.text, {super.key, this.trailing});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(2, 14, 2, 8),
      child: Row(
        children: [
          Container(width: 3, height: 16, decoration: BoxDecoration(color: FX.accent, borderRadius: BorderRadius.circular(3))),
          const SizedBox(width: 8),
          Expanded(
            child: Text(text, style: GoogleFonts.dmSans(fontSize: 14, fontWeight: FontWeight.w800, color: Colors.white)),
          ),
          ?trailing,
        ],
      ),
    );
  }
}

class StatTile extends StatelessWidget {
  final String label;
  final String value;
  final IconData icon;
  final Color? color;
  final VoidCallback? onTap;
  const StatTile({super.key, required this.label, required this.value, required this.icon, this.color, this.onTap});

  @override
  Widget build(BuildContext context) {
    final c = color ?? FX.accent;
    return FeatureCard(
      onTap: onTap,
      padding: const EdgeInsets.all(13),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(children: [
            Container(
              width: 36,
              height: 36,
              decoration: BoxDecoration(color: c.withValues(alpha: 0.14), borderRadius: BorderRadius.circular(11)),
              child: Icon(icon, color: c, size: 19),
            ),
            const SizedBox(width: 10),
            Expanded(child: Text(value, style: GoogleFonts.dmSans(fontSize: 20, fontWeight: FontWeight.w800, color: Colors.white))),
          ]),
          const SizedBox(height: 6),
          Text(label, maxLines: 2, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
        ],
      ),
    );
  }
}

class EmptyState extends StatelessWidget {
  final IconData icon;
  final String title;
  final String? message;
  final Widget? action;
  const EmptyState({super.key, required this.icon, required this.title, this.message, this.action});

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(28),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 64,
              height: 64,
              decoration: BoxDecoration(color: const Color(0x1F4ED2AA), borderRadius: BorderRadius.circular(20)),
              child: Icon(icon, size: 32, color: FX.accent),
            ),
            const SizedBox(height: 12),
            Text(title, textAlign: TextAlign.center, style: GoogleFonts.dmSans(fontSize: 16, fontWeight: FontWeight.w800, color: Colors.white)),
            if (message != null) ...[
              const SizedBox(height: 6),
              Text(message!, textAlign: TextAlign.center, style: GoogleFonts.dmSans(fontSize: 13, color: FX.sub, height: 1.4)),
            ],
            if (action != null) ...[const SizedBox(height: 14), action!],
          ],
        ),
      ),
    );
  }
}

/// Loads data with [loader] and renders it with [builder]; handles loading,
/// error (with retry) and pull-to-refresh.
class AsyncView<T> extends StatefulWidget {
  final Future<T> Function() loader;
  final Widget Function(BuildContext context, T data, Future<void> Function() reload) builder;
  final String? errorTitle;
  const AsyncView({super.key, required this.loader, required this.builder, this.errorTitle});

  @override
  State<AsyncView<T>> createState() => AsyncViewState<T>();
}

class AsyncViewState<T> extends State<AsyncView<T>> {
  T? _data;
  Object? _error;
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    reload();
  }

  Future<void> reload() async {
    setState(() {
      _loading = _data == null;
      _error = null;
    });
    try {
      final data = await widget.loader();
      if (!mounted) return;
      setState(() {
        _data = data;
        _loading = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = e;
        _loading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    if (_loading) return const Center(child: CircularProgressIndicator(color: FX.accent));
    if (_error != null && _data == null) {
      return EmptyState(
        icon: Icons.cloud_off_rounded,
        title: widget.errorTitle ?? 'Could not load data',
        message: errorText(_error!),
        action: FilledButton.icon(onPressed: reload, icon: const Icon(Icons.refresh_rounded), label: const Text('Retry')),
      );
    }
    return RefreshIndicator(color: FX.accent, backgroundColor: FX.sheet, onRefresh: reload, child: widget.builder(context, _data as T, reload));
  }
}

/// The original app's background: looping video with a teal tint, inside the
/// responsive phone/web shell, plus the dark feature theme.
class FeatureBackdrop extends StatelessWidget {
  final Widget child;
  final Widget? floatingActionButton;
  final Widget? bottomNavigationBar;
  const FeatureBackdrop({super.key, required this.child, this.floatingActionButton, this.bottomNavigationBar});

  @override
  Widget build(BuildContext context) {
    return ResponsiveShell(
      child: Theme(
        data: featureTheme(context),
        child: Scaffold(
          backgroundColor: Colors.transparent,
          floatingActionButton: floatingActionButton,
          bottomNavigationBar: bottomNavigationBar,
          body: VideoBackground(
            assetPath: 'assets/images/background.mp4',
            overlayOpacity: .48,
            tintColor: AppTheme.tealDeep,
            tintOpacity: .34,
            cardMargin: const EdgeInsets.all(14),
            cardRadius: 32,
            child: child,
          ),
        ),
      ),
    );
  }
}

/// Standard page for feature screens: back arrow + title row (white, like
/// the original sub-screens), optional tab bar, centred content column.
class FeatureScaffold extends StatelessWidget {
  final String title;
  final Widget body;
  final List<Widget>? actions;
  final Widget? floatingActionButton;
  final PreferredSizeWidget? bottom;
  final bool showBack;
  /// Web view only: width of the centred content column.
  final double webMaxWidth;
  const FeatureScaffold({super.key, required this.title, required this.body, this.actions, this.floatingActionButton, this.bottom, this.showBack = true, this.webMaxWidth = WebCentered.page});

  @override
  Widget build(BuildContext context) {
    final wide = ResponsiveShell.isWebPreview(context);
    return FeatureBackdrop(
      floatingActionButton: floatingActionButton,
      child: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(8, 6, 10, 4),
              child: Row(
                children: [
                  if (showBack && Navigator.of(context).canPop())
                    IconButton(
                      tooltip: 'Back',
                      onPressed: () => Navigator.of(context).maybePop(),
                      icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                    )
                  else
                    const SizedBox(width: 12),
                  Expanded(
                    child: Text(
                      title,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800),
                    ),
                  ),
                  ...?actions,
                ],
              ),
            ),
            ?bottom,
            Expanded(
              child: Align(
                alignment: Alignment.topCenter,
                child: ConstrainedBox(
                  constraints: BoxConstraints(maxWidth: wide ? webMaxWidth : double.infinity),
                  child: Padding(
                    padding: const EdgeInsets.only(top: 4),
                    child: body,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class KeyValueRow extends StatelessWidget {
  final String label;
  final String value;
  const KeyValueRow(this.label, this.value, {super.key});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(width: 92, child: Text(label, style: GoogleFonts.dmSans(fontSize: 13, color: FX.sub))),
          Expanded(child: Text(value, style: GoogleFonts.dmSans(fontSize: 13, fontWeight: FontWeight.w600, color: Colors.white))),
        ],
      ),
    );
  }
}

/// Simple text-input dialog. Returns null when cancelled.
Future<String?> promptText(BuildContext context, {required String title, String? hint, String? initial, String confirm = 'Save', int maxLines = 3, bool required = true}) {
  final controller = TextEditingController(text: initial);
  return showDialog<String>(
    context: context,
    builder: (ctx) => AlertDialog(
      title: Text(title),
      // 10.36: a compact pop-up, not a full-width sheet, on web.
      content: SizedBox(
        width: 420,
        child: TextField(
          controller: controller,
          autofocus: true,
          maxLines: maxLines,
          decoration: InputDecoration(hintText: hint),
        ),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel')),
        FilledButton(
          onPressed: () {
            final text = controller.text.trim();
            if (required && text.isEmpty) return;
            Navigator.pop(ctx, text);
          },
          child: Text(confirm),
        ),
      ],
    ),
  );
}

Future<bool> confirmDialog(BuildContext context, {required String title, String? message, String confirm = 'Confirm', bool destructive = false}) async {
  final result = await showDialog<bool>(
    context: context,
    builder: (ctx) => AlertDialog(
      title: Text(title),
      content: message == null ? null : Text(message),
      actions: [
        TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
        FilledButton(
          style: FilledButton.styleFrom(backgroundColor: destructive ? const Color(0xFFB3261E) : FX.button),
          onPressed: () => Navigator.pop(ctx, true),
          child: Text(confirm),
        ),
      ],
    ),
  );
  return result ?? false;
}

Future<DateTime?> pickDateTime(BuildContext context, {DateTime? initial, bool withTime = true}) async {
  final now = DateTime.now();
  final date = await showDatePicker(
    context: context,
    initialDate: initial ?? now.add(const Duration(days: 1)),
    firstDate: now,
    lastDate: now.add(const Duration(days: 365)),
  );
  if (date == null || !context.mounted) return null;
  if (!withTime) return DateTime(date.year, date.month, date.day, 12);
  final time = await showTimePicker(context: context, initialTime: const TimeOfDay(hour: 10, minute: 0));
  if (time == null) return null;
  return DateTime(date.year, date.month, date.day, time.hour, time.minute);
}

/// Image URLs from a hostel's `media` jsonb (list of strings or maps).
List<String> mediaUrls(dynamic media) {
  if (media is! List) return const [];
  final urls = <String>[];
  for (final item in media) {
    if (item is String && item.startsWith('http')) urls.add(item);
    if (item is Map) {
      final url = item['url'] ?? item['src'] ?? item['image_url'];
      if (url is String && url.startsWith('http')) urls.add(url);
    }
  }
  return urls;
}

class NetworkPhoto extends StatelessWidget {
  final String? url;
  final double? height;
  final double? width;
  final BorderRadius borderRadius;
  final BoxFit fit;
  const NetworkPhoto(this.url, {super.key, this.height, this.width, this.borderRadius = const BorderRadius.all(Radius.circular(14)), this.fit = BoxFit.cover});

  @override
  Widget build(BuildContext context) {
    final placeholder = Container(
      height: height,
      width: width,
      color: const Color(0xFF0A4A4B),
      alignment: Alignment.center,
      child: const Icon(Icons.apartment_rounded, color: FX.accent, size: 34),
    );
    return ClipRRect(
      borderRadius: borderRadius,
      child: url == null
          ? placeholder
          : Image.network(
              url!,
              height: height,
              width: width,
              fit: fit,
              errorBuilder: (context, error, stack) => placeholder,
              loadingBuilder: (context, child, progress) => progress == null ? child : placeholder,
            ),
    );
  }
}
