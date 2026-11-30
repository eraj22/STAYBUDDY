import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../../api.dart';
import '../../theme.dart';
import '../../widgets/feature_ui.dart';
import 'admin_registration_review_screen.dart';

/// Pending hostel registrations with status filter and sort (A-1).
class AdminRegistrationsView extends StatefulWidget {
  const AdminRegistrationsView({super.key});

  @override
  State<AdminRegistrationsView> createState() => _AdminRegistrationsViewState();
}

class _AdminRegistrationsViewState extends State<AdminRegistrationsView> {
  static const _filters = <String, String?>{
    'All pending': 'pending',
    'Submitted': 'submitted',
    'Info requested': 'more_information_requested',
    'Inspection': 'inspection_scheduled',
    'Conditional': 'conditionally_approved',
    'Approved': 'approved',
    'Rejected': 'rejected',
    'Everything': null,
  };
  String _filter = 'All pending';
  String _sort = 'oldest';
  String _search = '';
  final _key = GlobalKey<AsyncViewState<List<Map<String, dynamic>>>>();

  Future<List<Map<String, dynamic>>> _load() {
    final value = _filters[_filter];
    return Api().adminRegistrations(
      pendingOnly: value == 'pending',
      status: value == 'pending' ? null : value,
      sort: _sort,
    );
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        SizedBox(
          height: 48,
          child: ListView(
            scrollDirection: Axis.horizontal,
            padding: const EdgeInsets.symmetric(horizontal: 16),
            children: _filters.keys
                .map((label) => Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: ChoiceChip(
                        label: Text(label),
                        selected: _filter == label,
                        selectedColor: FX.accent.withValues(alpha: 0.18),
                        onSelected: (_) {
                          setState(() => _filter = label);
                          _key.currentState?.reload();
                        },
                      ),
                    ))
                .toList(),
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 8),
          child: Row(
            children: [
              Expanded(
                child: TextField(
                  decoration: const InputDecoration(isDense: true, hintText: 'Search hostel, owner or city', prefixIcon: Icon(Icons.search_rounded)),
                  onChanged: (v) => setState(() => _search = v.trim().toLowerCase()),
                ),
              ),
              const SizedBox(width: 10),
              DropdownButton<String>(
                value: _sort,
                underline: const SizedBox.shrink(),
                items: const [
                  DropdownMenuItem(value: 'oldest', child: Text('Oldest first')),
                  DropdownMenuItem(value: 'newest', child: Text('Newest first')),
                ],
                onChanged: (v) {
                  setState(() => _sort = v ?? 'oldest');
                  _key.currentState?.reload();
                },
              ),
            ],
          ),
        ),
        Expanded(
          child: AsyncView<List<Map<String, dynamic>>>(
            key: _key,
            loader: _load,
            builder: (context, items, reload) {
              final visible = items.where((a) {
                if (_search.isEmpty) return true;
                return [a['hostel_name'], a['owner_name'], a['owner_email'], a['city'], a['area']]
                    .any((v) => (v ?? '').toString().toLowerCase().contains(_search));
              }).toList();
              if (visible.isEmpty) {
                return ListView(children: const [EmptyState(icon: Icons.fact_check_outlined, title: 'No registrations here', message: 'Try another filter.')]);
              }
              return ListView.builder(
                padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
                physics: const AlwaysScrollableScrollPhysics(),
                itemCount: visible.length,
                itemBuilder: (context, i) => _RegistrationCard(
                  application: visible[i],
                  onOpen: () async {
                    await Navigator.push(
                      context,
                      MaterialPageRoute(builder: (_) => AdminRegistrationReviewScreen(applicationId: asInt(visible[i]['id'])!)),
                    );
                    reload();
                  },
                ),
              );
            },
          ),
        ),
      ],
    );
  }
}

class _RegistrationCard extends StatelessWidget {
  final Map<String, dynamic> application;
  final VoidCallback onOpen;
  const _RegistrationCard({required this.application, required this.onOpen});

  @override
  Widget build(BuildContext context) {
    final a = application;
    final photos = mediaUrls(a['media']);
    final submitted = DateTime.tryParse('${a['submitted_at'] ?? a['created_at']}');
    final waitingDays = submitted == null ? null : DateTime.now().difference(submitted).inDays;
    return FeatureCard(
      onTap: onOpen,
      padding: const EdgeInsets.all(12),
      child: Row(
        children: [
          NetworkPhoto(photos.isEmpty ? null : photos.first, width: 84, height: 84),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(a['hostel_name']?.toString() ?? 'Unnamed hostel',
                    style: GoogleFonts.dmSans(fontWeight: FontWeight.w800, fontSize: 15), overflow: TextOverflow.ellipsis),
                const SizedBox(height: 4),
                StatusChip(a['status']?.toString() ?? ''),
                const SizedBox(height: 4),
                Text('${a['owner_name'] ?? ''} • ${a['area'] ?? ''}${a['area'] != null ? ', ' : ''}${a['city'] ?? ''}',
                    style: GoogleFonts.dmSans(fontSize: 12.5, color: FX.sub)),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 12,
                  children: [
                    _meta(Icons.description_outlined, '${a['document_count'] ?? 0} docs'),
                    _meta(Icons.checklist_rounded, '${a['checklist_done'] ?? 0}/${a['checklist_total'] ?? 0} checks'),
                    if (waitingDays != null) _meta(Icons.schedule_rounded, waitingDays == 0 ? 'today' : '$waitingDays d waiting'),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _meta(IconData icon, String text) => Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 14, color: FX.muted),
          const SizedBox(width: 3),
          Text(text, style: GoogleFonts.dmSans(fontSize: 12, color: FX.sub)),
        ],
      );
}
