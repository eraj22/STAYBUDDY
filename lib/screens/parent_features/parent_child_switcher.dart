import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';

/// P-1: switch between linked children. The choice is persisted, and
/// `Api.getParentChildren()` returns the selected child first, so every
/// parent screen follows it.
class ChildSwitcher extends StatelessWidget {
  final List<Map<String, dynamic>> children;
  final int? selectedId;
  final ValueChanged<int> onChanged;
  final bool dark;
  const ChildSwitcher({super.key, required this.children, required this.selectedId, required this.onChanged, this.dark = false});

  @override
  Widget build(BuildContext context) {
    if (children.isEmpty) return const SizedBox.shrink();
    final fg = dark ? Colors.white : FX.text;
    if (children.length == 1) {
      return Row(children: [
        Icon(Icons.child_care_rounded, color: dark ? AppTheme.tealMint : FX.accent, size: 18),
        const SizedBox(width: 6),
        Text('${children.first['name']}', style: GoogleFonts.dmSans(color: fg, fontWeight: FontWeight.w700)),
      ]);
    }
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        children: children.map((c) {
          final id = asInt(c['id']);
          final selected = id == selectedId;
          return Padding(
            padding: const EdgeInsets.only(right: 8),
            child: ChoiceChip(
              avatar: CircleAvatar(
                backgroundColor: selected ? Colors.white : FX.accent,
                child: Text('${c['name']}'.substring(0, 1).toUpperCase(), style: TextStyle(fontSize: 11, color: selected ? FX.button : Colors.white)),
              ),
              label: Text('${c['name']}'),
              selected: selected,
              selectedColor: FX.button,
              backgroundColor: const Color(0xB0003030),
              side: const BorderSide(color: Color(0xFF2D6966)),
              checkmarkColor: Colors.white,
              labelStyle: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w700),
              onSelected: (_) {
                if (id != null) onChanged(id);
              },
            ),
          );
        }).toList(),
      ),
    );
  }
}

/// Loads children and keeps the selection for parent feature screens.
mixin ParentChildState<T extends StatefulWidget> on State<T> {
  List<Map<String, dynamic>> children = const [];
  int? childId;
  bool childrenLoaded = false;

  Future<void> loadChildren() async {
    final list = await Api().parentChildren();
    if (!mounted) return;
    setState(() {
      children = list;
      childId = list.isEmpty ? null : asInt(list.first['id']);
      childrenLoaded = true;
    });
  }

  Future<void> selectChild(int id) async {
    await Api().selectParentChild(id);
    if (!mounted) return;
    setState(() {
      childId = id;
      final index = children.indexWhere((c) => asInt(c['id']) == id);
      if (index > 0) children = [children[index], ...children.where((c) => asInt(c['id']) != id)];
    });
    onChildChanged();
  }

  void onChildChanged() {}

  Widget childHeader() => Padding(
        padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
        child: ChildSwitcher(children: children, selectedId: childId, onChanged: selectChild),
      );

  Widget noChild() => const EmptyState(icon: Icons.family_restroom_rounded, title: 'No linked child', message: 'Ask your child to send you a StayBuddy invitation.');
}
