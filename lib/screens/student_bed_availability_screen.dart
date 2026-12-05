import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

import '../api.dart';
import '../theme.dart';
import '../utils/currency.dart';
import '../widgets/responsive_shell.dart';
import '../widgets/video_background.dart';

class StudentBedAvailabilityScreen extends StatefulWidget {
  const StudentBedAvailabilityScreen({
    super.key,
    required this.hostelId,
    required this.hostelName,
  });

  final int hostelId;
  final String hostelName;

  @override
  State<StudentBedAvailabilityScreen> createState() =>
      _StudentBedAvailabilityScreenState();
}

class _StudentBedAvailabilityScreenState
    extends State<StudentBedAvailabilityScreen> {
  List<Map<String, dynamic>> _rooms = const [];
  List<Map<String, dynamic>> _requests = const [];
  final _reasonController = TextEditingController();
  int? _selectedRoomId;
  int? _pendingRequestId;
  String? _selectedBedNumber;
  bool _loading = true;
  bool _submitting = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void dispose() {
    _reasonController.dispose();
    super.dispose();
  }

  Future<void> _load() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final responses = await Future.wait([
        Api().getBedAvailability(widget.hostelId),
        Api().getStudentRoomChangeRequests(),
      ]);
      final result = Map<String, dynamic>.from(responses[0] as Map);
      final rooms = List<dynamic>.from(result['rooms'] as List? ?? const [])
          .whereType<Map>()
          .map((room) => Map<String, dynamic>.from(room))
          .map((room) {
        final beds = List<dynamic>.from(room['beds'] as List? ?? const [])
            .whereType<Map>()
            .map((bed) => Map<String, dynamic>.from(bed))
            .toList();
        final availableBeds = beds
            .where((bed) => bed['status'] == 'available')
            .toList();
        return {...room, 'beds': beds, 'available_beds': availableBeds};
      }).where((room) => (room['available_beds'] as List).isNotEmpty).toList();
      final requests = List<Map<String, dynamic>>.from(
        (responses[1] as List)
            .whereType<Map>()
            .map((request) => Map<String, dynamic>.from(request))
            .where((request) => '${request['hostel_id']}' == '${widget.hostelId}'),
      );
      Map<String, dynamic>? pendingRequest;
      for (final request in requests) {
        if (request['status']?.toString().toLowerCase() == 'pending') {
          pendingRequest = request;
          break;
        }
      }
      if (mounted) {
        setState(() {
          _rooms = rooms;
          _requests = requests;
          _pendingRequestId = int.tryParse('${pendingRequest?['id'] ?? ''}');
          if (pendingRequest != null) {
            _reasonController.text = pendingRequest['reason']?.toString() ?? '';
            if (_selectedRoomId == null || _selectedBedNumber == null) {
              final targetRoomId = int.tryParse('${pendingRequest['requested_room_id'] ?? ''}');
              final targetBed = pendingRequest['requested_bed_number']?.toString();
              final targetIsAvailable = rooms.any((room) =>
                  int.tryParse('${room['id']}') == targetRoomId &&
                  (room['available_beds'] as List).any((bed) => bed['bed_number']?.toString() == targetBed));
              if (targetIsAvailable) {
                _selectedRoomId = targetRoomId;
                _selectedBedNumber = targetBed;
              }
            }
          }
          final selectedStillFree = rooms.any((room) {
            if (int.tryParse(room['id']?.toString() ?? '') != _selectedRoomId) return false;
            return List<Map<String, dynamic>>.from(room['available_beds'] as List)
                .any((bed) => bed['bed_number']?.toString() == _selectedBedNumber);
          });
          if (!selectedStillFree) {
            _selectedRoomId = null;
            _selectedBedNumber = null;
          }
        });
      }
    } catch (error) {
      if (mounted) {
        setState(() => _error = error.toString().replaceFirst('Exception: ', ''));
      }
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  Future<void> _sendRoomChangeRequest() async {
    if (_selectedRoomId == null || _selectedBedNumber == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Choose an available bed first.')),
      );
      return;
    }
    if (_reasonController.text.trim().length < 3) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Please add a short reason for your request.')),
      );
      return;
    }
    final isUpdating = _pendingRequestId != null;
    setState(() => _submitting = true);
    try {
      if (_pendingRequestId != null) {
        await Api().updateRoomChangeRequest(
          hostelId: widget.hostelId,
          requestId: _pendingRequestId!,
          reason: _reasonController.text,
          requestedRoomId: _selectedRoomId!,
          requestedBedNumber: _selectedBedNumber!,
        );
      } else {
        await Api().createRoomChangeRequest(
          hostelId: widget.hostelId,
          reason: _reasonController.text,
          requestedRoomId: _selectedRoomId!,
          requestedBedNumber: _selectedBedNumber!,
        );
      }
      _reasonController.clear();
      if (mounted) {
        setState(() {
          _selectedRoomId = null;
          _selectedBedNumber = null;
        });
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(
          content: Text(isUpdating
              ? 'Your pending room / bed request was updated.'
              : 'Room / bed request sent to your warden.'),
        ));
      }
      await _load();
    } catch (error) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text(error.toString().replaceFirst('Exception: ', ''))),
        );
      }
    } finally {
      if (mounted) setState(() => _submitting = false);
    }
  }

  bool get _hasPendingRequest => _requests.any(
        (request) => request['status']?.toString().toLowerCase() == 'pending' &&
            '${request['hostel_id']}' == '${widget.hostelId}',
      );

  @override
  Widget build(BuildContext context) => ResponsiveShell(
        child: Scaffold(
          backgroundColor: Colors.transparent,
          body: VideoBackground(
            assetPath: 'assets/images/background.mp4',
            overlayOpacity: .48,
            tintColor: AppTheme.tealDeep,
            tintOpacity: .34,
            cardMargin: const EdgeInsets.all(14),
            cardRadius: 32,
            child: SafeArea(
              child: Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.fromLTRB(12, 8, 16, 8),
                    child: Row(
                      children: [
                        IconButton(
                          onPressed: () => Navigator.pop(context),
                          icon: const Icon(Icons.arrow_back_rounded, color: Colors.white),
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text('Submit Room/Bed Change Request', maxLines: 1, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800)),
                              Text(widget.hostelName, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 13)),
                            ],
                          ),
                        ),
                        IconButton(
                          tooltip: 'Refresh availability',
                          onPressed: _loading ? null : _load,
                          icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint),
                        ),
                      ],
                    ),
                  ),
                  Expanded(
                    child: Center(
                      child: SizedBox(
                        width: ResponsiveShell.isWebPreview(context)
                            ? 900
                            : double.infinity,
                        child: _loading
                            ? const Center(
                                child: CircularProgressIndicator(
                                  color: AppTheme.tealMint,
                                ),
                              )
                            : RefreshIndicator(
                                onRefresh: _load,
                                color: AppTheme.tealMint,
                                child: ListView(
                                  physics:
                                      const AlwaysScrollableScrollPhysics(),
                                  padding: const EdgeInsets.fromLTRB(
                                    20,
                                    16,
                                    20,
                                    30,
                                  ),
                                  children: [
                                    _intro(),
                                    const SizedBox(height: 18),
                                    if (_error != null)
                                      _message(
                                        _error!,
                                        Icons.cloud_off_rounded,
                                      )
                                    else if (_rooms.isEmpty)
                                      _message(
                                        'There are no available beds at this time.',
                                        Icons.bed_outlined,
                                      )
                                    else
                                      ..._rooms.map(_roomCard),
                                    const SizedBox(height: 4),
                                    _roomChangeRequestCard(),
                                    const SizedBox(height: 16),
                                    _requestHistoryCard(),
                                  ],
                                ),
                              ),
                            ),
                      ),
                    ),
                ],
              ),
            ),
          ),
        ),
      );

  Widget _intro() => Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: const Color(0xD0003837),
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: AppTheme.tealMint.withOpacity(.35)),
        ),
        child: Row(
          children: [
            const Icon(Icons.bed_rounded, color: AppTheme.tealMint, size: 26),
            const SizedBox(width: 12),
            Expanded(
              child: Text(
                'Compare room facilities and live bed availability, then submit or update your request for a different room or bed.',
                style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 14, height: 1.4),
              ),
            ),
          ],
        ),
      );

  Widget _roomCard(Map<String, dynamic> room) {
    final roomId = int.tryParse(room['id']?.toString() ?? '');
    final beds = List<Map<String, dynamic>>.from(room['beds'] as List? ?? const []);
    final availableBeds = List<Map<String, dynamic>>.from(room['available_beds'] as List? ?? const []);
    final capacity = int.tryParse(room['capacity']?.toString() ?? '') ?? beds.length;
    final rent = int.tryParse(room['monthly_rent']?.toString() ?? '');
    final amenities = List<String>.from(room['amenities'] as List? ?? const [])
        .map((item) => item.trim())
        .where((item) => item.isNotEmpty)
        .toSet();
    final hasAcAmenity = amenities.any((item) {
      final normalized = item.toLowerCase();
      return normalized == 'ac' || normalized.contains('air conditioning');
    });
    final hasAc = room['ac_included'] == true || hasAcAmenity;
    final otherAmenities = amenities.where((item) {
      final normalized = item.toLowerCase();
      return normalized != 'ac' && !normalized.contains('air conditioning');
    }).toList();
    final rawFloor = room['floor_label']?.toString().trim() ?? '';
    final floor = rawFloor.isEmpty
        ? 'Floor not listed'
        : rawFloor.toLowerCase().startsWith('floor')
            ? rawFloor
            : 'Floor $rawFloor';
    return Container(
      margin: const EdgeInsets.only(bottom: 11),
      padding: const EdgeInsets.all(15),
      decoration: BoxDecoration(
        color: const Color(0xD000292A),
        borderRadius: BorderRadius.circular(19),
        border: Border.all(color: Colors.white.withOpacity(.12)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(color: AppTheme.tealMint.withOpacity(.12), borderRadius: BorderRadius.circular(13)),
                child: const Icon(Icons.meeting_room_outlined, color: AppTheme.tealMint),
              ),
              const SizedBox(width: 11),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('$floor · Room ${room['room_number'] ?? '—'}', style: GoogleFonts.dmSans(color: Colors.white, fontWeight: FontWeight.w800)),
                    Text('${room['room_type'] ?? 'Room'} · ${availableBeds.length} of $capacity beds free', style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 13)),
                  ],
                ),
              ),
            ],
          ),
          if (rent != null) ...[
            const SizedBox(height: 10),
            _detailLine(Icons.payments_outlined, 'Monthly rent', formatPkr(rent)),
          ],
          const SizedBox(height: 10),
          Text('Room facilities', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w800)),
          const SizedBox(height: 7),
          if (otherAmenities.isEmpty)
            Text('No room-specific facilities listed.', style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 13))
          else
            Wrap(
              spacing: 7,
              runSpacing: 7,
              children: otherAmenities.map((amenity) => _facilityChip(amenity)).toList(),
            ),
          const SizedBox(height: 7),
          _facilityChip(hasAc ? 'AC included' : 'AC not listed'),
          const SizedBox(height: 10),
          Text('Beds', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w800)),
          const SizedBox(height: 7),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            // Only free beds can be requested.
            children: beds.where((bed) => bed['status'] == 'available').map((bed) => _bedChip(bed, roomId)).toList(),
          ),
          if ((room['notes']?.toString().trim().isNotEmpty ?? false)) ...[
            const SizedBox(height: 11),
            _detailLine(Icons.info_outline_rounded, 'Room notes', room['notes'].toString()),
          ],
        ],
      ),
    );
  }

  Widget _roomChangeRequestCard() => Container(
        padding: const EdgeInsets.all(15),
        decoration: BoxDecoration(
          color: const Color(0xD0003837),
          borderRadius: BorderRadius.circular(19),
          border: Border.all(color: AppTheme.tealMint.withOpacity(.28)),
        ),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text('Submit Room/Bed Change Request', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14, fontWeight: FontWeight.w800)),
          const SizedBox(height: 5),
          Text('Tap an available bed above, add a reason, and send it to your warden for review.', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 13, height: 1.35)),
          if (_selectedRoomId != null && _selectedBedNumber != null) ...[
            const SizedBox(height: 10),
            _message('Selected: ${_selectedRoomLabel()} · Bed $_selectedBedNumber', Icons.check_circle_outline_rounded),
          ],
          const SizedBox(height: 10),
          TextField(
            controller: _reasonController,
            enabled: !_submitting,
            onChanged: (_) => setState(() {}),
            minLines: 2,
            maxLines: 3,
            maxLength: 2000,
            style: GoogleFonts.dmSans(color: Colors.white, fontSize: 14),
            decoration: InputDecoration(
              labelText: 'Reason for your request',
              labelStyle: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 13),
              counterStyle: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 12),
              filled: true,
              fillColor: const Color(0xAA002423),
              enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: BorderSide(color: AppTheme.tealMint.withOpacity(.30))),
              focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(14), borderSide: const BorderSide(color: AppTheme.tealMint, width: 1.5)),
            ),
          ),
          if (_hasPendingRequest) ...[
            const SizedBox(height: 2),
            Text('You have a request waiting for your warden. You can change the selected bed or reason and update it.', style: GoogleFonts.dmSans(color: const Color(0xFFFFD180), fontSize: 13)),
          ],
          const SizedBox(height: 6),
          Align(
            alignment: Alignment.centerRight,
            child: FilledButton.icon(
              onPressed: _submitting || _selectedRoomId == null || _selectedBedNumber == null || _reasonController.text.trim().length < 3 ? null : _sendRoomChangeRequest,
              icon: _submitting ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white)) : const Icon(Icons.send_rounded, size: 16),
              label: Text(_submitting ? 'Sending…' : _hasPendingRequest ? 'Update request' : 'Send to warden'),
              style: FilledButton.styleFrom(backgroundColor: AppTheme.teal, foregroundColor: Colors.white),
            ),
          ),
        ]),
      );

  String _selectedRoomLabel() {
    for (final room in _rooms) {
      if (int.tryParse(room['id']?.toString() ?? '') == _selectedRoomId) {
        final floor = room['floor_label']?.toString() ?? 'Floor';
        return '$floor · Room ${room['room_number'] ?? '—'}';
      }
    }
    return 'Selected room';
  }

  Widget _requestHistoryCard() => Container(
        padding: const EdgeInsets.all(15),
        decoration: BoxDecoration(
          color: const Color(0xD000292A),
          borderRadius: BorderRadius.circular(19),
          border: Border.all(color: Colors.white.withOpacity(.12)),
        ),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Expanded(child: Text('My room / bed requests', style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w800))),
            IconButton(tooltip: 'Refresh', onPressed: _loading ? null : _load, icon: const Icon(Icons.refresh_rounded, color: AppTheme.tealMint, size: 19)),
          ]),
          if (_requests.isEmpty)
            Text('No room or bed requests yet.', style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 13))
          else
            ..._requests.take(5).map((request) {
              final room = request['room_number']?.toString();
              final target = room == null
                  ? 'Selected room / bed'
                  : '${request['floor_label'] ?? 'Floor'} · Room $room · Bed ${request['requested_bed_number'] ?? '—'}';
              final status = request['status']?.toString() ?? 'pending';
              return ListTile(
                dense: true,
                contentPadding: EdgeInsets.zero,
                title: Text(target, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13, fontWeight: FontWeight.w700)),
                subtitle: Text(request['reason']?.toString() ?? '', maxLines: 2, overflow: TextOverflow.ellipsis, style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 12)),
                trailing: Text(status.toUpperCase(), style: GoogleFonts.dmSans(color: status.toLowerCase() == 'pending' ? const Color(0xFFFFD180) : AppTheme.tealMint, fontSize: 12, fontWeight: FontWeight.w800)),
              );
            }),
        ]),
      );

  Widget _detailLine(IconData icon, String label, String value) => Padding(
        padding: const EdgeInsets.only(bottom: 5),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Icon(icon, color: AppTheme.tealMint, size: 15),
          const SizedBox(width: 7),
          Text('$label: ', style: GoogleFonts.dmSans(color: const Color(0xFF9FC1BE), fontSize: 13, fontWeight: FontWeight.w700)),
          Expanded(child: Text(value, style: GoogleFonts.dmSans(color: Colors.white, fontSize: 13))),
        ]),
      );

  Widget _facilityChip(String label) => Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
        decoration: BoxDecoration(color: (label.startsWith('AC not') ? const Color(0xFFFFD180) : AppTheme.tealMint).withOpacity(.09), borderRadius: BorderRadius.circular(16), border: Border.all(color: (label.startsWith('AC not') ? const Color(0xFFFFD180) : AppTheme.tealMint).withOpacity(.23))),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          Icon(label.startsWith('AC not') ? Icons.ac_unit_rounded : _facilityIcon(label), size: 13, color: label.startsWith('AC not') ? const Color(0xFFFFD180) : AppTheme.tealMint),
          const SizedBox(width: 5),
          Text(label, style: GoogleFonts.dmSans(color: label.startsWith('AC not') ? const Color(0xFFFFD180) : AppTheme.tealMint, fontSize: 12, fontWeight: FontWeight.w700)),
        ]),
      );

  IconData _facilityIcon(String label) {
    final text = label.toLowerCase();
    if (text.contains('air conditioning') || text == 'ac' || text.startsWith('ac ')) return Icons.ac_unit_rounded;
    if (text.contains('bath') || text.contains('water')) return Icons.shower_outlined;
    if (text.contains('wifi') || text.contains('internet')) return Icons.wifi_rounded;
    if (text.contains('balcony')) return Icons.balcony_outlined;
    if (text.contains('table') || text.contains('study')) return Icons.desk_outlined;
    if (text.contains('cupboard') || text.contains('wardrobe')) return Icons.inventory_2_outlined;
    if (text.contains('heater')) return Icons.local_fire_department_outlined;
    if (text.contains('tv') || text.contains('cable')) return Icons.tv_outlined;
    return Icons.check_circle_outline_rounded;
  }

  Widget _bedChip(Map<String, dynamic> bed, int? roomId) {
    final isCurrent = bed['is_current_bed'] == true;
    final status = bed['status']?.toString() ?? 'inactive';
    final available = status == 'available';
    final bedNumber = bed['bed_number']?.toString() ?? '—';
    if (available && !isCurrent && roomId != null) {
      final selected = _selectedRoomId == roomId && _selectedBedNumber == bedNumber;
      return ChoiceChip(
        label: Text('Bed $bedNumber · Available'),
        selected: selected,
        onSelected: _submitting
            ? null
            : (_) => setState(() {
                  _selectedRoomId = roomId;
                  _selectedBedNumber = bedNumber;
                }),
        selectedColor: AppTheme.teal,
        backgroundColor: const Color(0xFF0B4C4A),
        disabledColor: const Color(0xFF0B4C4A),
        labelStyle: GoogleFonts.dmSans(color: Colors.white, fontSize: 12, fontWeight: FontWeight.w700),
        side: BorderSide(color: selected ? AppTheme.tealMint : AppTheme.tealMint.withOpacity(.28)),
      );
    }
    final color = available ? AppTheme.tealMint : Colors.white54;
    final label = isCurrent ? 'Your bed' : available ? 'Available' : status == 'occupied' ? 'Occupied' : 'Unavailable';
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 7),
      decoration: BoxDecoration(color: color.withOpacity(.10), borderRadius: BorderRadius.circular(18), border: Border.all(color: color.withOpacity(.28))),
      child: Text('Bed $bedNumber · $label', style: GoogleFonts.dmSans(color: color, fontSize: 12, fontWeight: FontWeight.w700)),
    );
  }

  Widget _message(String text, IconData icon) => Container(
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(color: const Color(0xC900292A), borderRadius: BorderRadius.circular(17), border: Border.all(color: Colors.white.withOpacity(.1))),
        child: Row(children: [Icon(icon, color: AppTheme.tealMint), const SizedBox(width: 10), Expanded(child: Text(text, style: GoogleFonts.dmSans(color: const Color(0xFFB7D8D4), fontSize: 14))) ]),
      );
}
