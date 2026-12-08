import 'package:flutter/material.dart';

import '../../api.dart';
import '../student_announcements_screen.dart';

/// Parent view of the child's hostel announcements. It uses the same
/// day-by-day screen (with the date picker) as the student portal.
class ParentAnnouncementsScreen extends StatefulWidget {
  const ParentAnnouncementsScreen({super.key});

  @override
  State<ParentAnnouncementsScreen> createState() => _ParentAnnouncementsScreenState();
}

class _ParentAnnouncementsScreenState extends State<ParentAnnouncementsScreen> {
  int? _studentId;
  String _hostelName = '';

  Future<List<dynamic>> _loadRows() async {
    if (_studentId == null) {
      final children = await Api().getParentChildren();
      if (children.isEmpty || children.first is! Map) return const [];
      final child = children.first as Map;
      _studentId = int.tryParse(child['id']?.toString() ?? '');
      final id = _studentId;
      if (id != null) {
        try {
          final info = await Api().parentChildHostel(id);
          final name = (Api().mapOf(info['hostel'])['name'] ?? '').toString();
          if (name.isNotEmpty && mounted) setState(() => _hostelName = name);
        } catch (_) {}
      }
    }
    final id = _studentId;
    if (id == null) return const [];
    return Api().getParentChildAnnouncements(id);
  }

  @override
  Widget build(BuildContext context) {
    return StudentAnnouncementsScreen(
      hostelId: 0,
      hostelName: _hostelName.isEmpty ? 'Your child\'s hostel' : _hostelName,
      loadRows: _loadRows,
    );
  }
}
